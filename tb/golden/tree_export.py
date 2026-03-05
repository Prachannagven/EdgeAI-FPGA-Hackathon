#!/usr/bin/env python3
"""tree_export.py — Export HistGBR trees to FPGA-friendly hex files.

Packed 64-bit node format:
  [63]     is_leaf         (1 bit)
  [62:56]  feature_idx     (7 bits, unsigned, 0-105)
  [55:40]  threshold       (16 bits, INT16 Q8.7, signed two's complement)
  [39:33]  left_child_idx  (7 bits, unsigned)
  [32:26]  right_child_idx (7 bits, unsigned)
  [25:10]  leaf_value      (16 bits, INT16 Q2.13, signed two's complement)
  [9:0]    padding         (10 bits, zero)

Output files (per horizon h=0..5):
  rtl/trees/mem/trees_h{h}.hex      — 16-hex-digit lines, all nodes concatenated
  rtl/trees/mem/offsets_h{h}.hex    — 4-hex-digit lines, tree base addresses (16-bit)
  rtl/trees/mem/meta_h{h}.txt      — n_trees, baseline_q213 (hex), total_nodes

For unit testing:
  rtl/trees/mem/test_tree.hex       — synthetic 2-tree node data (12 nodes)
  rtl/trees/mem/test_offsets.hex    — synthetic tree offsets [0, 7]
  rtl/trees/mem/test_features.hex   — 3 test vectors × 106 INT16 features
  rtl/trees/mem/test_expected.hex   — expected: leaf0, leaf1, sum per test case
"""

import pickle, io, os, sys
import numpy as np

# --- CPUUnpickler for CUDA→CPU model loading ---
try:
    import torch

    class CPUUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "torch.storage" and name == "_load_from_bytes":
                return lambda b: torch.load(
                    io.BytesIO(b), map_location="cpu", weights_only=False
                )
            return super().find_class(module, name)

except ImportError:
    CPUUnpickler = pickle.Unpickler

# --- Constants ---
THRESH_FRAC = 7  # Q8.7 for thresholds (matches feature format)
LEAF_FRAC = 13  # Q2.13 for leaf values
N_FEATS = 106


# ---------------------------------------------------------------------------
def to_int16(val_float, frac_bits):
    """Convert float to INT16 fixed-point (clamped)."""
    scaled = round(val_float * (1 << frac_bits))
    return max(-32768, min(32767, int(scaled)))


def pack_node(is_leaf, feat_idx, thresh_q87, left, right, leaf_q213):
    """Pack a single tree node into a 64-bit word."""
    word = (int(bool(is_leaf)) & 1) << 63
    word |= (feat_idx & 0x7F) << 56
    word |= (thresh_q87 & 0xFFFF) << 40
    word |= (left & 0x7F) << 33
    word |= (right & 0x7F) << 26
    word |= (leaf_q213 & 0xFFFF) << 10
    return word


# ---------------------------------------------------------------------------
def export_horizon(tree_model, horizon_idx, out_dir):
    """Export one horizon's trees to hex files. Returns (n_trees, baseline, total_nodes)."""
    n_trees = tree_model.n_iter_
    baseline = float(np.asarray(tree_model._baseline_prediction).flat[0])
    baseline_q213 = to_int16(baseline, LEAF_FRAC)

    all_packed = []  # flat list of 64-bit packed node words
    offsets = []  # tree base addresses (index into all_packed)

    for t in range(n_trees):
        nodes = tree_model._predictors[t][0].nodes
        offsets.append(len(all_packed))
        for node in nodes:
            is_leaf = bool(node["is_leaf"])
            feat_idx = int(node["feature_idx"]) if not is_leaf else 0
            thresh = (
                to_int16(float(node["num_threshold"]), THRESH_FRAC)
                if not is_leaf
                else 0
            )
            left = int(node["left"]) if not is_leaf else 0
            right = int(node["right"]) if not is_leaf else 0
            leaf_val = to_int16(float(node["value"]), LEAF_FRAC) if is_leaf else 0
            all_packed.append(
                pack_node(is_leaf, feat_idx, thresh, left, right, leaf_val)
            )

    total_nodes = len(all_packed)

    # Write node hex (16-hex-digit per line)
    with open(os.path.join(out_dir, f"trees_h{horizon_idx}.hex"), "w") as f:
        for word in all_packed:
            f.write(f"{word:016x}\n")

    # Write offsets hex (4-hex-digit per line, 16-bit values)
    with open(os.path.join(out_dir, f"offsets_h{horizon_idx}.hex"), "w") as f:
        for off in offsets:
            f.write(f"{off:04x}\n")

    # Write metadata
    with open(os.path.join(out_dir, f"meta_h{horizon_idx}.txt"), "w") as f:
        f.write(f"{n_trees}\n")
        f.write(f"{baseline_q213 & 0xFFFF:04x}\n")
        f.write(f"{total_nodes}\n")

    return n_trees, baseline, total_nodes


# ---------------------------------------------------------------------------
def generate_test_files(out_dir):
    """Generate synthetic test trees and vectors for RTL unit testing."""

    # --- Synthetic Tree 0 (depth 2, 7 nodes) ---
    #  Node 0: feat[0] <= 64 (0.5 Q8.7)? → left=1, right=2
    #  Node 1: feat[1] <= -64 (-0.5 Q8.7)? → left=3, right=4
    #  Node 2: feat[2] <= 128 (1.0 Q8.7)? → left=5, right=6
    #  Node 3 (leaf): val =  819  ( 0.10  Q2.13)
    #  Node 4 (leaf): val = -410  (-0.05  Q2.13)
    #  Node 5 (leaf): val =  1638 ( 0.20  Q2.13)
    #  Node 6 (leaf): val = -819  (-0.10  Q2.13)
    tree0 = [
        pack_node(0, 0, 64, 1, 2, 0),  # root
        pack_node(0, 1, -64, 3, 4, 0),  # internal
        pack_node(0, 2, 128, 5, 6, 0),  # internal
        pack_node(1, 0, 0, 0, 0, 819),  # leaf  0.10
        pack_node(1, 0, 0, 0, 0, -410),  # leaf -0.05
        pack_node(1, 0, 0, 0, 0, 1638),  # leaf  0.20
        pack_node(1, 0, 0, 0, 0, -819),  # leaf -0.10
    ]

    # --- Synthetic Tree 1 (depth 2, 5 nodes) ---
    #  Node 0: feat[3] <= 0? → left=1, right=2
    #  Node 1 (leaf): val =  410  ( 0.05 Q2.13)
    #  Node 2: feat[4] <= 64 (0.5 Q8.7)? → left=3, right=4
    #  Node 3 (leaf): val = -164  (-0.02 Q2.13)
    #  Node 4 (leaf): val =  246  ( 0.03 Q2.13)
    tree1 = [
        pack_node(0, 3, 0, 1, 2, 0),  # root
        pack_node(1, 0, 0, 0, 0, 410),  # leaf  0.05
        pack_node(0, 4, 64, 3, 4, 0),  # internal
        pack_node(1, 0, 0, 0, 0, -164),  # leaf -0.02
        pack_node(1, 0, 0, 0, 0, 246),  # leaf  0.03
    ]

    all_nodes = tree0 + tree1  # 12 nodes total
    offsets = [0, len(tree0)]  # [0, 7]

    # Write test node hex
    with open(os.path.join(out_dir, "test_tree.hex"), "w") as f:
        for word in all_nodes:
            f.write(f"{word:016x}\n")

    # Write test offsets
    with open(os.path.join(out_dir, "test_offsets.hex"), "w") as f:
        for off in offsets:
            f.write(f"{off:04x}\n")

    # --- Test vectors ---
    #  TC0: feat[0]=32(0.25), feat[1]=-96(-0.75), feat[3]=-128(-1.0)
    #    Tree0: 32<=64→L→n1, -96<=-64→L→n3 → leaf=819
    #    Tree1: -128<=0→L→n1 → leaf=410
    #    Sum = 1229
    #
    #  TC1: feat[0]=128(1.0), feat[2]=64(0.5), feat[3]=64(0.5), feat[4]=128(1.0)
    #    Tree0: 128>64→R→n2, 64<=128→L→n5 → leaf=1638
    #    Tree1: 64>0→R→n2, 128>64→R→n4 → leaf=246
    #    Sum = 1884
    #
    #  TC2: feat[0]=128(1.0), feat[2]=256(2.0), feat[3]=-64(-0.5), feat[4]=32(0.25)
    #    Tree0: 128>64→R→n2, 256>128→R→n6 → leaf=-819
    #    Tree1: -64<=0→L→n1 → leaf=410
    #    Sum = -409

    test_cases = [
        {"feats": {0: 32, 1: -96, 3: -128}, "leaf0": 819, "leaf1": 410, "sum": 1229},
        {
            "feats": {0: 128, 2: 64, 3: 64, 4: 128},
            "leaf0": 1638,
            "leaf1": 246,
            "sum": 1884,
        },
        {
            "feats": {0: 128, 2: 256, 3: -64, 4: 32},
            "leaf0": -819,
            "leaf1": 410,
            "sum": -409,
        },
    ]

    # Write feature vectors: N_TESTS × N_FEATS consecutive INT16 hex values
    with open(os.path.join(out_dir, "test_features.hex"), "w") as f:
        for tc in test_cases:
            for i in range(N_FEATS):
                val = tc["feats"].get(i, 0)
                f.write(f"{val & 0xFFFF:04x}\n")

    # Write expected: leaf0(16), leaf1(16), sum(32) per test case
    with open(os.path.join(out_dir, "test_expected.hex"), "w") as f:
        for tc in test_cases:
            f.write(f'{tc["leaf0"] & 0xFFFF:04x}\n')
            f.write(f'{tc["leaf1"] & 0xFFFF:04x}\n')
            f.write(f'{tc["sum"]   & 0xFFFFFFFF:08x}\n')

    # Write test meta
    with open(os.path.join(out_dir, "test_meta.txt"), "w") as f:
        f.write("2\n")  # n_trees
        f.write("0000\n")  # baseline = 0 (Q2.13 hex)
        f.write(f"{len(all_nodes)}\n")  # total nodes

    print(
        f"  Synthetic test: {len(test_cases)} vectors, "
        f"{len(all_nodes)} nodes, {len(offsets)} trees"
    )


# ---------------------------------------------------------------------------
def main():
    import warnings

    warnings.filterwarnings("ignore")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
    model_path = os.path.join(
        project_root, "model_weights", "hybrid_v3_noblend", "hybrid.pkl"
    )
    out_dir = os.path.join(project_root, "rtl", "trees", "mem")
    os.makedirs(out_dir, exist_ok=True)

    # 1) Synthetic test files (always generated, no model needed)
    print("Generating synthetic test files...")
    generate_test_files(out_dir)

    # 2) Real model export
    if os.path.exists(model_path):
        print(f"Loading model from {model_path}...")
        with open(model_path, "rb") as f:
            state = CPUUnpickler(f).load()

        trees = state["tree_aug"]
        print(f"Exporting {len(trees)} horizons...")
        for h, t in enumerate(trees):
            nt, bl, nn = export_horizon(t, h, out_dir)
            print(f"  H{h}: {nt:3d} trees, {nn:5d} nodes, baseline={bl:+.6f}")
    else:
        print(f"Model not found at {model_path}, skipping real model export.")

    print("Done.")


if __name__ == "__main__":
    main()
