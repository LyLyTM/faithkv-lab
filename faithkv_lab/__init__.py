"""faithkv-lab: toy simulation of faithfulness collapse in cross-model KV sharing."""
from .core import (
    World, Translator, attend, decode, evaluate, evaluate_two_hop,
    exhaustive_subset, fit_translator, quantize, residual_novelty,
    select_tokens, translator_mse, upload_bytes,
)

__all__ = [
    "World", "Translator", "attend", "decode", "evaluate",
    "evaluate_two_hop", "exhaustive_subset", "fit_translator", "quantize",
    "residual_novelty", "select_tokens", "translator_mse", "upload_bytes",
]
__version__ = "0.1.0"
