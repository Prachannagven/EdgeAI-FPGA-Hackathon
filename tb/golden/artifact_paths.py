from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent.parent
QUANT_DIR = ROOT / "weights" / "quantized_weights"
GOLDEN_DIR = QUANT_DIR / "golden"
STREAM_EVAL_DIR = GOLDEN_DIR / "stream_eval"
SPI_EVAL_DIR = GOLDEN_DIR / "spi_eval"
BLOCK_EVAL_DIR = GOLDEN_DIR / "block_eval"

INT16_WEIGHTS_NPZ = QUANT_DIR / "tcnlite_int16.npz"
INT16_META_JSON = QUANT_DIR / "tcnlite_int16_meta.json"
QUANT_RESULTS_JSON = QUANT_DIR / "quantization_results.json"
LATEST_CHECKPOINT = ROOT / "weights" / "model_weights" / "tcnn_lite_20260329_050123" / "best_model.pt"