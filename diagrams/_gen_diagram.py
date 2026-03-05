"""Generate the HybridForecaster inference-pipeline Excalidraw diagram."""

import json, pathlib, itertools

OUT = pathlib.Path(__file__).with_name("hybrid_inference_pipeline.excalidraw")

# ── helpers ────────────────────────────────────────────────────────────────
_seed = itertools.count(100_000)


def _s():
    return next(_seed)


def rect(id, x, y, w, h, stroke, bg, sw=1.5, bound_text=None, extra_bound=None):
    be = []
    if bound_text:
        be.append({"id": bound_text, "type": "text"})
    if extra_bound:
        for b in extra_bound:
            be.append(b)
    return {
        "type": "rectangle",
        "id": id,
        "x": x,
        "y": y,
        "width": w,
        "height": h,
        "strokeColor": stroke,
        "backgroundColor": bg,
        "fillStyle": "solid",
        "strokeWidth": sw,
        "strokeStyle": "solid",
        "roughness": 0,
        "opacity": 100,
        "angle": 0,
        "seed": _s(),
        "version": 1,
        "versionNonce": _s(),
        "isDeleted": False,
        "groupIds": [],
        "roundness": {"type": 3},
        "boundElements": be or None,
        "link": None,
        "locked": False,
    }


def text(
    id,
    x,
    y,
    w,
    h,
    txt,
    fs=12,
    color="#374151",
    align="left",
    valign="middle",
    container=None,
    ff=3,
    lh=1.25,
):
    return {
        "type": "text",
        "id": id,
        "x": x,
        "y": y,
        "width": w,
        "height": h,
        "text": txt,
        "originalText": txt,
        "fontSize": fs,
        "fontFamily": ff,
        "textAlign": align,
        "verticalAlign": valign,
        "strokeColor": color,
        "backgroundColor": "transparent",
        "fillStyle": "solid",
        "strokeWidth": 1,
        "strokeStyle": "solid",
        "roughness": 0,
        "opacity": 100,
        "angle": 0,
        "seed": _s(),
        "version": 1,
        "versionNonce": _s(),
        "isDeleted": False,
        "groupIds": [],
        "boundElements": None,
        "link": None,
        "locked": False,
        "containerId": container,
        "lineHeight": lh,
    }


def arrow(
    id,
    x,
    y,
    pts,
    stroke="#475569",
    sw=1.5,
    style="solid",
    start_bind=None,
    end_bind=None,
):
    return {
        "type": "arrow",
        "id": id,
        "x": x,
        "y": y,
        "width": abs(pts[-1][0] - pts[0][0]) or 1,
        "height": abs(pts[-1][1] - pts[0][1]) or 1,
        "strokeColor": stroke,
        "backgroundColor": "transparent",
        "fillStyle": "solid",
        "strokeWidth": sw,
        "strokeStyle": style,
        "roughness": 0,
        "opacity": 100,
        "angle": 0,
        "seed": _s(),
        "version": 1,
        "versionNonce": _s(),
        "isDeleted": False,
        "groupIds": [],
        "boundElements": None,
        "link": None,
        "locked": False,
        "points": pts,
        "startBinding": start_bind,
        "endBinding": end_bind,
        "startArrowhead": None,
        "endArrowhead": "arrow",
    }


def ellipse(id, x, y, w, h, stroke, bg, sw=2):
    return {
        "type": "ellipse",
        "id": id,
        "x": x,
        "y": y,
        "width": w,
        "height": h,
        "strokeColor": stroke,
        "backgroundColor": bg,
        "fillStyle": "solid",
        "strokeWidth": sw,
        "strokeStyle": "solid",
        "roughness": 0,
        "opacity": 100,
        "angle": 0,
        "seed": _s(),
        "version": 1,
        "versionNonce": _s(),
        "isDeleted": False,
        "groupIds": [],
        "boundElements": None,
        "link": None,
        "locked": False,
    }


def diamond(id, x, y, w, h, stroke, bg, sw=1.5):
    return {
        "type": "diamond",
        "id": id,
        "x": x,
        "y": y,
        "width": w,
        "height": h,
        "strokeColor": stroke,
        "backgroundColor": bg,
        "fillStyle": "solid",
        "strokeWidth": sw,
        "strokeStyle": "solid",
        "roughness": 0,
        "opacity": 100,
        "angle": 0,
        "seed": _s(),
        "version": 1,
        "versionNonce": _s(),
        "isDeleted": False,
        "groupIds": [],
        "roundness": {"type": 2},
        "boundElements": None,
        "link": None,
        "locked": False,
    }


# ── Colour palette ─────────────────────────────────────────────────────────
C_STREAM_BG = "#fff7ed"
C_STREAM_S = "#ea580c"
C_BUFFER_BG = "#f8fafc"
C_BUFFER_S = "#64748b"
C_EXTRACT_BG = "#fef3c7"
C_EXTRACT_S = "#d97706"
C_NEURAL_BG = "#f5f3ff"
C_NEURAL_S = "#7c3aed"
C_TCN_BG = "#ede9fe"
C_TCN_S = "#7c3aed"
C_POOL_BG = "#eff6ff"
C_POOL_S = "#2563eb"
C_TRUNK_BG = "#f0fdfa"
C_TRUNK_S = "#0d9488"
C_HEAD_BG = "#3b82f6"
C_HEAD_S = "#1e40af"
C_FEAT_BG = "#f0f9ff"
C_FEAT_S = "#0369a1"
C_TREE_BG = "#fffbeb"
C_TREE_S = "#d97706"
C_BLEND_BG = "#ecfdf5"
C_BLEND_S = "#059669"
C_OUT_BG = "#059669"
C_OUT_S = "#047857"
C_DIM = "#94a3b8"  # shape annotations
C_ARROW = "#475569"
C_ARROW_SKIP = "#94a3b8"
C_TITLE = "#1e293b"
C_HEADING = "#1e40af"

# ── Layout constants ───────────────────────────────────────────────────────
LX = 30  # neural column left
NW = 630  # neural column width
RX = 780  # right column left
RW = 420  # right column width
NC = LX + NW // 2  # neural centre x  = 345
RC = RX + RW // 2  # right centre x   = 990

els = []  # accumulate elements

# ════════════════════════════════════════════════════════════════════════════
#  TITLE
# ════════════════════════════════════════════════════════════════════════════
els.append(
    text(
        "title",
        150,
        10,
        900,
        30,
        "HybridForecaster  —  Inference Pipeline",
        fs=24,
        color=C_TITLE,
        align="center",
    )
)
els.append(
    text(
        "subtitle",
        100,
        44,
        1050,
        18,
        "41,654 neural params (frozen)  ·  6× HistGBM trees  (tree_aug only)  ·  RF ≈ 29 min",
        fs=13,
        color=C_DIM,
        align="center",
    )
)

# ════════════════════════════════════════════════════════════════════════════
#  LIVE STREAM
# ════════════════════════════════════════════════════════════════════════════
y = 78
els.append(
    rect(
        "stream", 260, y, 580, 50, C_STREAM_S, C_STREAM_BG, sw=2, bound_text="stream_t"
    )
)
els.append(
    text(
        "stream_t",
        270,
        y + 5,
        560,
        40,
        "⚡ LIVE POWER STREAM — new p(t) arrives each minute",
        fs=15,
        color=C_STREAM_S,
        align="center",
        container="stream",
    )
)

# arrow stream → buffer
y_arr = y + 52
els.append(arrow("a_s2b", 550, y_arr, [[0, 0], [0, 22]], C_STREAM_S, sw=2))

# ════════════════════════════════════════════════════════════════════════════
#  STREAM BUFFER
# ════════════════════════════════════════════════════════════════════════════
y = 152
els.append(
    rect(
        "buffer",
        LX,
        y,
        NW + 120 + RW,
        72,
        C_BUFFER_S,
        C_BUFFER_BG,
        bound_text="buffer_t",
    )
)
els.append(
    text(
        "buffer_t",
        LX + 10,
        y + 4,
        NW + 100 + RW,
        64,
        "STREAM BUFFER  —  circular buffer retaining last 1,440+ readings\n"
        "Available at timestep t:  [ p(t−1439), p(t−1438), … , p(t−1), p(t) ]\n"
        "Also cached:  rolling means/stds (incrementally updated), timestamp metadata",
        fs=12,
        color="#374151",
        align="center",
        container="buffer",
    )
)

# 2 arrows fanning out
y_fan = y + 74
els.append(arrow("a_b2x", 180, y_fan, [[0, 0], [0, 34]], C_BUFFER_S))
els.append(arrow("a_b2f", RC, y_fan, [[0, 0], [0, 34]], C_BUFFER_S))

# ════════════════════════════════════════════════════════════════════════════
#  INPUT EXTRACTION  (row at y=260)
# ════════════════════════════════════════════════════════════════════════════
ey = 260
# --- x window ---
els.append(
    rect("xwin", LX, ey, 200, 60, C_EXTRACT_S, C_EXTRACT_BG, bound_text="xwin_t")
)
els.append(
    text(
        "xwin_t",
        LX + 5,
        ey + 5,
        190,
        50,
        "x  (1, 50, 1)\nlast 50 readings",
        fs=13,
        color="#92400e",
        align="center",
        container="xwin",
    )
)

# --- on-the-fly features (tall box, right column) ---
feat_h = 290
els.append(rect("feats", RX, ey, RW, feat_h, C_FEAT_S, C_FEAT_BG, bound_text="feats_t"))
els.append(
    text(
        "feats_t",
        RX + 10,
        ey + 6,
        RW - 20,
        feat_h - 12,
        "ON-THE-FLY FEATURE EXTRACTION\n"
        "42 scalars · computed per timestep from buffer\n"
        "\n"
        " 1  Last 5 values  [p(t−4)…p(t)]          → (5)\n"
        " 2  Lag deltas  Δ₁, Δ₅, Δ₁₅, Δ₃₀          → (4)\n"
        " 3  Rolling means  9 windows (5…1440 min)  → (9)\n"
        " 4  Rolling stds   4 windows (15…1440 min) → (4)\n"
        " 5  Power stats    avg at hr/day/wk/mon    → (4)\n"
        " 6  Cyclic time    sin/cos(hr,dow,mon)     → (6)\n"
        " 7  Autocorr    4 lags (5-30, 15-60, …)   → (4)\n"
        " 8  Range       rolling max−min [30,360,1440 min]  → (3)\n"
        " 9  EMA         α=[0.1, 0.3, 0.7]         → (3)\n"
        "───────────────────────────────────────\n"
        "                    aug_feats → (1, 42)",
        fs=12,
        color="#0c4a6e",
        align="left",
        container="feats",
    )
)

feat_bot = ey + feat_h  # 550

# ════════════════════════════════════════════════════════════════════════════
#  NEURAL BRANCH  label
# ════════════════════════════════════════════════════════════════════════════
els.append(
    text(
        "lbl_neural",
        LX,
        ey - 20,
        300,
        18,
        "── NEURAL BRANCH (frozen weights) ──",
        fs=13,
        color=C_HEADING,
    )
)
els.append(
    text(
        "lbl_features",
        RX,
        ey - 20,
        RW,
        18,
        "── FEATURE BRANCH ──",
        fs=13,
        color=C_HEADING,
    )
)

# ════════════════════════════════════════════════════════════════════════════
#  INPUT AUGMENTATION
# ════════════════════════════════════════════════════════════════════════════
# arrow x_win → input_aug
els.append(arrow("a_x2ia", 130, ey + 62, [[0, 0], [0, 26]], C_EXTRACT_S))

ia_y = 350
els.append(rect("iaug", LX, ia_y, NW, 85, C_NEURAL_S, C_NEURAL_BG, bound_text="iaug_t"))
els.append(
    text(
        "iaug_t",
        LX + 10,
        ia_y + 5,
        NW - 20,
        75,
        "INPUT AUGMENTATION  (0 params)\n"
        "x_t   = x.permute(0,2,1)               → (1, 1, 50)\n"
        "Δ¹    = pad(diff(x_t), left=1)          → (1, 1, 50)\n"
        "Δ²    = pad(diff(Δ¹),  left=1)          → (1, 1, 50)\n"
        "x_aug = cat([x_t, Δ¹, Δ²], dim=1)      → (1, 3, 50)",
        fs=12,
        color="#374151",
        align="left",
        container="iaug",
    )
)

# arrow iaug → tcn0
ia_bot = ia_y + 87
els.append(arrow("a_ia2t0", NC, ia_bot, [[0, 0], [0, 22]], C_NEURAL_S))
els.append(
    text("dim_ia", NC + 10, ia_bot + 2, 90, 15, "(1, 3, 50)", fs=11, color=C_DIM)
)

# ════════════════════════════════════════════════════════════════════════════
#  TCN BACKBONE heading
# ════════════════════════════════════════════════════════════════════════════
tcn_title_y = ia_bot + 22
els.append(
    text(
        "tcn_hdr",
        LX,
        tcn_title_y,
        NW,
        18,
        "TCN BACKBONE  (4,336 params · 3 blocks · dilation 1→2→4 · RF ≈ 29)",
        fs=13,
        color=C_TCN_S,
    )
)

# ════════════════════════════════════════════════════════════════════════════
#  TCN Block 0
# ════════════════════════════════════════════════════════════════════════════
t0_y = tcn_title_y + 22
t0_h = 122
els.append(rect("tcn0", LX, t0_y, NW, t0_h, C_TCN_S, C_TCN_BG, bound_text="tcn0_t"))
els.append(
    text(
        "tcn0_t",
        LX + 10,
        t0_y + 5,
        NW - 20,
        t0_h - 10,
        "Block 0  (dilation=1 · 1,072 params)\n"
        " CausalConv1d(3→16,  k=3, d=1)  pad=2   (1,3,50)→(1,16,50)   160p\n"
        " LayerNorm(16) → GELU → Dropout(0.1)                           32p\n"
        " CausalConv1d(16→16, k=3, d=1)  pad=2   (1,16,50)→(1,16,50)  784p\n"
        " LayerNorm(16) → GELU → Dropout(0.1)                           32p\n"
        " Skip : Conv1d(3→16, k=1)               (1,3,50)→(1,16,50)     64p\n"
        " out  = h + skip(x)                      → (1, 16, 50)",
        fs=11,
        color="#374151",
        align="left",
        container="tcn0",
    )
)

# arrow tcn0 → tcn1
t0_bot = t0_y + t0_h + 2
els.append(arrow("a_t02t1", NC, t0_bot, [[0, 0], [0, 18]], C_TCN_S))
els.append(text("dim_t0", NC + 10, t0_bot, 90, 15, "(1, 16, 50)", fs=11, color=C_DIM))

# ════════════════════════════════════════════════════════════════════════════
#  TCN Block 1
# ════════════════════════════════════════════════════════════════════════════
t1_y = t0_bot + 20
t1_h = 108
els.append(rect("tcn1", LX, t1_y, NW, t1_h, C_TCN_S, C_TCN_BG, bound_text="tcn1_t"))
els.append(
    text(
        "tcn1_t",
        LX + 10,
        t1_y + 5,
        NW - 20,
        t1_h - 10,
        "Block 1  (dilation=2 · 1,632 params)\n"
        " CausalConv1d(16→16, k=3, d=2)  pad=4  (1,16,50)→(1,16,50)   784p\n"
        " LayerNorm(16) → GELU → Dropout(0.1)                           32p\n"
        " CausalConv1d(16→16, k=3, d=2)  pad=4  (1,16,50)→(1,16,50)   784p\n"
        " LayerNorm(16) → GELU → Dropout(0.1)                           32p\n"
        " Skip : Identity (channels match)        out = h + x  → (1, 16, 50)",
        fs=11,
        color="#374151",
        align="left",
        container="tcn1",
    )
)

t1_bot = t1_y + t1_h + 2
els.append(arrow("a_t12t2", NC, t1_bot, [[0, 0], [0, 18]], C_TCN_S))

# ════════════════════════════════════════════════════════════════════════════
#  TCN Block 2
# ════════════════════════════════════════════════════════════════════════════
t2_y = t1_bot + 20
t2_h = 108
els.append(rect("tcn2", LX, t2_y, NW, t2_h, C_TCN_S, C_TCN_BG, bound_text="tcn2_t"))
els.append(
    text(
        "tcn2_t",
        LX + 10,
        t2_y + 5,
        NW - 20,
        t2_h - 10,
        "Block 2  (dilation=4 · 1,632 params)\n"
        " CausalConv1d(16→16, k=3, d=4)  pad=8  (1,16,50)→(1,16,50)   784p\n"
        " LayerNorm(16) → GELU → Dropout(0.1)                           32p\n"
        " CausalConv1d(16→16, k=3, d=4)  pad=8  (1,16,50)→(1,16,50)   784p\n"
        " LayerNorm(16) → GELU → Dropout(0.1)                           32p\n"
        " Skip : Identity                         out = h + x  → (1, 16, 50)",
        fs=11,
        color="#374151",
        align="left",
        container="tcn2",
    )
)

t2_bot = t2_y + t2_h + 2
els.append(arrow("a_t22pool", NC, t2_bot, [[0, 0], [0, 18]], C_TCN_S))
els.append(text("dim_t2", NC + 10, t2_bot, 90, 15, "(1, 16, 50)", fs=11, color=C_DIM))

# ════════════════════════════════════════════════════════════════════════════
#  MULTI-SCALE POOL
# ════════════════════════════════════════════════════════════════════════════
pool_y = t2_bot + 22
pool_h = 95
els.append(
    rect("pool", LX, pool_y, NW, pool_h, C_POOL_S, C_POOL_BG, bound_text="pool_t")
)
els.append(
    text(
        "pool_t",
        LX + 10,
        pool_y + 5,
        NW - 20,
        pool_h - 10,
        "MultiScalePoolSmall  (0 params)\n"
        " Global mean   x.mean(dim=−1)              → (1, 16)\n"
        " Last-5 flat   x[:,:,−5:].flatten(1)       → (1, 80)  [16×5]\n"
        " Mean-10       x[:,:,−10:].mean(dim=−1)    → (1, 16)\n"
        " Mean-20       x[:,:,−20:].mean(dim=−1)    → (1, 16)\n"
        " cat(all)                                   → (1, 128)",
        fs=11,
        color="#374151",
        align="left",
        container="pool",
    )
)

# shortcut (small box beside pool)
sc_y = pool_y + pool_h + 8
els.append(rect("shortcut", LX, sc_y, 290, 35, C_POOL_S, C_POOL_BG, bound_text="sc_t"))
els.append(
    text(
        "sc_t",
        LX + 5,
        sc_y + 3,
        280,
        30,
        "Shortcut  (0p)  [x[:,-1], Δ¹[:,-1]] → (1, 2)",
        fs=11,
        color="#374151",
        align="left",
        container="shortcut",
    )
)

# arrow pool → concat
pool_bot = sc_y + 37
els.append(arrow("a_pool2cat", NC, pool_bot, [[0, 0], [0, 18]], C_POOL_S))

# ════════════════════════════════════════════════════════════════════════════
#  CONCATENATE
# ════════════════════════════════════════════════════════════════════════════
cat_y = pool_bot + 20
cat_h = 45
els.append(
    rect("catbox", LX, cat_y, NW, cat_h, C_POOL_S, C_POOL_BG, bound_text="cat_t")
)
els.append(
    text(
        "cat_t",
        LX + 10,
        cat_y + 5,
        NW - 20,
        cat_h - 10,
        "CONCAT  (0 params)   cat([pool(128), aug_feats(42), shortcut(2)])  → (1, 172)",
        fs=12,
        color="#374151",
        align="center",
        container="catbox",
    )
)

# dashed arrow: aug_feats from feature branch → concat (right-to-left cross-column)
# Horizontal from RC (right col center) offset left to NC, arriving at cat_y mid
_feats2cat_dx = NC - RC
_feats2cat_dy = cat_y + cat_h // 2 - (feat_bot + 2)
els.append(
    arrow(
        "a_feats2cat",
        RC,
        feat_bot + 2,
        [[0, 0], [0, _feats2cat_dy // 2], [_feats2cat_dx, _feats2cat_dy]],
        C_FEAT_S,
        sw=1.5,
        style="dashed",
    )
)
els.append(
    text(
        "lbl_feats2cat",
        NC + 15,
        feat_bot + 30,
        120,
        15,
        "aug_feats (1,42) →",
        fs=10,
        color=C_FEAT_S,
    )
)

# arrow cat → trunk
cat_bot = cat_y + cat_h + 2
els.append(arrow("a_cat2trk", NC, cat_bot, [[0, 0], [0, 18]], C_POOL_S))
els.append(text("dim_cat", NC + 10, cat_bot, 80, 15, "(1, 172)", fs=11, color=C_DIM))

# ════════════════════════════════════════════════════════════════════════════
#  SHARED TRUNK
# ════════════════════════════════════════════════════════════════════════════
trk_y = cat_bot + 22
trk_h = 115
els.append(
    rect("trunk", LX, trk_y, NW, trk_h, C_TRUNK_S, C_TRUNK_BG, bound_text="trk_t")
)
els.append(
    text(
        "trk_t",
        LX + 10,
        trk_y + 5,
        NW - 20,
        trk_h - 10,
        "SHARED TRUNK  (30,784 params)  →  repr (1, 64)\n"
        " Linear(172→128)   W:[128,172] b:[128]   22,144p   (1,172)→(1,128)\n"
        " LayerNorm(128)                              256p\n"
        " GELU → Dropout(0.1)\n"
        " Linear(128→64)    W:[64,128]  b:[64]     8,256p   (1,128)→(1,64)\n"
        " LayerNorm(64)                               128p\n"
        " GELU → Dropout(0.1)                       → repr (1, 64)",
        fs=11,
        color="#374151",
        align="left",
        container="trunk",
    )
)

# arrow trunk → heads
trk_bot = trk_y + trk_h + 2
els.append(arrow("a_trk2hd", NC - 100, trk_bot, [[0, 0], [0, 22]], C_TRUNK_S))
els.append(
    text("dim_repr", NC - 80, trk_bot + 2, 90, 15, "repr (1, 64)", fs=11, color=C_DIM)
)

# ════════════════════════════════════════════════════════════════════════════
#  repr → tree_aug  (cross-connection: horizontal right then down)
# ════════════════════════════════════════════════════════════════════════════
# arrow from right edge of trunk box going right to tree_aug
repr_arrow_y = trk_y + trk_h // 2
taug_y_target = trk_y + trk_h + 100  # will be calculated properly below

# We'll add this arrow after defining tree_aug position

# ════════════════════════════════════════════════════════════════════════════
#  6× PREDICTION HEADS
# ════════════════════════════════════════════════════════════════════════════
hd_y = trk_bot + 26
hd_h = 108
els.append(
    rect("heads", LX, hd_y, NW, hd_h, C_HEAD_S, C_HEAD_BG, sw=2, bound_text="hd_t")
)
els.append(
    text(
        "hd_t",
        LX + 10,
        hd_y + 5,
        NW - 20,
        hd_h - 10,
        "6× PREDICTION HEADS  (6,534 params — 1,089 each)\n"
        "Each head h ∈ {5min, 30min, 1hr, 6hr, 12hr, 1day}:\n"
        " Linear(64→16)   W:[16,64] b:[16]     1,040p   (1,64)→(1,16)\n"
        " LayerNorm(16) → GELU → Dropout(0.1)     32p\n"
        " Linear(16→1)    W:[1,16]  b:[1]          17p   (1,16)→(1,1)\n"
        "\n"
        "cat(6 heads)  →  pred_neural (1, 6)",
        fs=11,
        color="#ffffff",
        align="left",
        container="heads",
    )
)

hd_bot = hd_y + hd_h + 2

# ════════════════════════════════════════════════════════════════════════════
#  TREE ENSEMBLES  (right column, aligned with trunk/heads)
# ════════════════════════════════════════════════════════════════════════════
# label
tree_lbl_y = trk_y - 22
els.append(
    text(
        "lbl_trees",
        RX,
        tree_lbl_y,
        RW,
        18,
        "── TREE ENSEMBLES (frozen) ──",
        fs=13,
        color=C_HEADING,
    )
)

# --- tree_aug (aligns with trunk, no tree_plain) ---
ta_y = trk_y
ta_h = 112
els.append(rect("taug", RX, ta_y, RW, ta_h, C_TREE_S, C_TREE_BG, bound_text="ta_t"))
els.append(
    text(
        "ta_t",
        RX + 10,
        ta_y + 5,
        RW - 20,
        ta_h - 10,
        "tree_aug  ·  6× HistGradientBoostingRegressor\n"
        "Input: cat([aug_feats, repr]) = (1, 106)\n"
        "             ── 42 ── + ── 64 ──\n"
        "Trees see learned neural temporal patterns\n"
        "\n"
        "6 independent .predict()  →  pred_aug (1, 6)",
        fs=11,
        color="#374151",
        align="left",
        container="taug",
    )
)

ta_mid_y = ta_y + ta_h // 2

# ── dashed arrow: aug_feats → tree_aug (main feature feed) ───────────────
els.append(
    arrow(
        "a_f2ta",
        RC,
        feat_bot + 2,
        [[0, 0], [0, ta_y - feat_bot - 4]],
        C_FEAT_S,
        sw=1.5,
        style="dashed",
    )
)
els.append(
    text("dim_aug", RC + 10, feat_bot + 20, 80, 15, "(1, 42)", fs=11, color=C_DIM)
)

# ── repr arrow: trunk → tree_aug (horizontal cross-connection) ─────
repr_x_start = LX + NW + 2  # right edge of trunk
repr_x_end = RX - 2  # left edge of tree_aug
repr_arr_y = trk_y + trk_h // 2 + 15
delta_x = repr_x_end - repr_x_start
delta_y = ta_mid_y - repr_arr_y
els.append(
    arrow(
        "a_repr2ta",
        repr_x_start,
        repr_arr_y,
        [[0, 0], [delta_x * 0.4, 0], [delta_x, delta_y]],
        C_TRUNK_S,
        sw=2,
        style="solid",
    )
)
els.append(
    text(
        "lbl_repr",
        repr_x_start + 10,
        repr_arr_y - 18,
        110,
        15,
        "repr (1, 64) →",
        fs=11,
        color=C_TRUNK_S,
    )
)

# ════════════════════════════════════════════════════════════════════════════
#  PARALLEL NOTE  (between branches)
# ════════════════════════════════════════════════════════════════════════════
note_y = ta_y + 5
els.append(
    text(
        "note_par",
        LX + NW + 10,
        note_y,
        110,
        15,
        "⟵ waits for\n    repr",
        fs=10,
        color=C_DIM,
    )
)

# ════════════════════════════════════════════════════════════════════════════
#  OUTPUT  (direct from tree_aug — no blend layer)
# ════════════════════════════════════════════════════════════════════════════
ta_bot = ta_y + ta_h + 2
hd_bot_ref = hd_bot

# pred_neural label (training-only signal, not used in final prediction)
els.append(
    arrow(
        "a_hd2pn", NC - 60, hd_bot_ref, [[0, 0], [0, 22]], C_HEAD_S, sw=2
    )
)
els.append(
    text(
        "lbl_pn", NC - 50, hd_bot_ref + 5, 180, 30,
        "pred_neural (1,6)\n[used for repr training only]",
        fs=10, color=C_DIM,
    )
)

# arrow from tree_aug directly to output
out_y = max(hd_bot_ref + 60, ta_bot + 35)
els.append(
    arrow(
        "a_ta2out",
        RC,
        ta_bot,
        [[0, 0], [0, out_y - ta_bot - 2]],
        C_TREE_S,
        sw=2,
    )
)
els.append(
    text("lbl_pa", RC + 10, ta_bot + 5, 120, 15, "pred_aug (1,6)", fs=11, color=C_DIM)
)

els.append(ellipse("output", 350, out_y, 300, 58, C_OUT_S, C_OUT_BG, sw=3))
els.append(
    text(
        "out_t",
        380,
        out_y + 8,
        250,
        42,
        "FINAL PREDICTION\npred_aug (1, 6)  [kW]",
        fs=14,
        color="#ffffff",
        align="center",
        container="output",
    )
)

# horizons footer
els.append(
    text(
        "horizons",
        270,
        out_y + 65,
        500,
        18,
        "Horizons: 5 min  ·  30 min  ·  1 hr  ·  6 hr  ·  12 hr  ·  1 day",
        fs=13,
        color=C_DIM,
        align="center",
    )
)

# ════════════════════════════════════════════════════════════════════════════
#  INFERENCE TIMING NOTE  (bottom-right)
# ════════════════════════════════════════════════════════════════════════════
els.append(
    text(
        "note_timing",
        RX,
        out_y + 5,
        RW,
        45,
        "Inference latency ≈ 1–2 ms (GPU)\n"
        "  Neural forward:   ~0.5 ms  (repr only)\n"
        "  tree_aug:         ~0.3 ms  (after repr)",
        fs=11,
        color=C_DIM,
    )
)

# ════════════════════════════════════════════════════════════════════════════
#  Write
# ════════════════════════════════════════════════════════════════════════════
doc = {
    "type": "excalidraw",
    "version": 2,
    "source": "https://excalidraw.com",
    "elements": els,
    "appState": {
        "viewBackgroundColor": "#ffffff",
        "gridSize": 20,
    },
    "files": {},
}

OUT.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Wrote {len(els)} elements → {OUT}")
