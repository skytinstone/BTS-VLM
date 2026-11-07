"""BTS: Treating Blind Trust Syndrome in Language Priors."""
from .model import load_model, make_prompt, build_inputs
from .score import bts_score, js_divergence
from .decoding import generate, contrastive_logits, DecodeResult

__all__ = ["load_model", "make_prompt", "build_inputs", "bts_score", "js_divergence",
           "generate", "contrastive_logits", "DecodeResult"]
__version__ = "0.1.0"
