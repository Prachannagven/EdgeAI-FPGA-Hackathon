"""
utils/model_io.py
-----------------
Helpers for saving and loading TCNN_lite checkpoints.

Checkpoint folder layout
------------------------
model_wieghts/<run_name>/
    config.json        – full model + training metadata (JSON-serialisable)
    best_model.pth     – state-dict at lowest validation loss
    last_model.pth     – state-dict at the final epoch
    losses.json        – {"train": [...], "val": [...]} per-epoch losses
    scaler.pkl         – sklearn StandardScaler used for feature normalisation
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import torch


# ── Save ──────────────────────────────────────────────────────────────────────


def save_checkpoint(
    model,
    config: dict[str, Any],
    run_dir: str | Path,
    train_losses: list[float],
    val_losses: list[float],
    scaler=None,
    is_best: bool = False,
) -> None:
    """
    Persist everything needed to reproduce and reload a training run.

    Parameters
    ----------
    model        : TCNN_lite instance (or any nn.Module with a get_config())
    config       : dict written once to config.json; should include model kwargs
                   plus any training meta you want to track.
    run_dir      : path to the per-run checkpoint directory (created if absent)
    train_losses : list of per-epoch training losses accumulated so far
    val_losses   : list of per-epoch validation losses accumulated so far
    scaler       : optional sklearn scaler; persisted as scaler.pkl
    is_best      : if True, also writes best_model.pth
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # config.json – written once (first call); never overwritten so manual
    # edits survive across resumed runs.
    config_path = run_dir / "config.json"
    if not config_path.exists():
        with open(config_path, "w") as fh:
            json.dump(config, fh, indent=2)

    # losses.json – overwritten every call so it always reflects the latest state
    losses_path = run_dir / "losses.json"
    with open(losses_path, "w") as fh:
        json.dump({"train": train_losses, "val": val_losses}, fh, indent=2)

    # last_model.pth – always the most-recent epoch
    # Unwrap torch.compile (if used) so state_dict keys stay clean.
    raw_model = getattr(model, "_orig_mod", model)
    torch.save(raw_model.state_dict(), run_dir / "last_model.pth")

    # best_model.pth – only when the caller signals improvement
    if is_best:
        torch.save(raw_model.state_dict(), run_dir / "best_model.pth")

    # scaler.pkl
    if scaler is not None:
        with open(run_dir / "scaler.pkl", "wb") as fh:
            pickle.dump(scaler, fh)


# ── Load ──────────────────────────────────────────────────────────────────────


def load_model_from_checkpoint(
    run_dir: str | Path,
    weights: str = "best",
    device: str = "cpu",
):
    """
    Rebuild a TCNN_lite from a checkpoint folder.

    Parameters
    ----------
    run_dir : path to the folder that holds config.json + *.pth
    weights : "best"  → loads best_model.pth
              "last"  → loads last_model.pth
    device  : torch device string, e.g. "cpu", "cuda", "cuda:0"

    Returns
    -------
    model : TCNN_lite, loaded, moved to `device`, set to eval() mode
    """
    # Import here to avoid circular imports at module level
    from models.TCNN_lite import TCNN_lite  # noqa: PLC0415

    run_dir = Path(run_dir)

    with open(run_dir / "config.json") as fh:
        config = json.load(fh)

    # config may be nested {"model": {...}, "training": {...}} or flat
    model_cfg = config.get("model", config)
    model = TCNN_lite.from_config(model_cfg)

    weights_file = "best_model.pth" if weights == "best" else "last_model.pth"
    weights_path = run_dir / weights_file
    if not weights_path.exists():
        # Fall back gracefully
        alt = "last_model.pth" if weights == "best" else "best_model.pth"
        weights_path = run_dir / alt

    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def load_scaler(run_dir: str | Path):
    """Load the sklearn scaler persisted in a checkpoint folder."""
    with open(Path(run_dir) / "scaler.pkl", "rb") as fh:
        return pickle.load(fh)


def load_losses(run_dir: str | Path) -> dict[str, list[float]]:
    """Return {"train": [...], "val": [...]} from the checkpoint folder."""
    with open(Path(run_dir) / "losses.json") as fh:
        return json.load(fh)
