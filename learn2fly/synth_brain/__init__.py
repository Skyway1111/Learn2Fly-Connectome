"""Synthetic 10x fly-blueprint brain for text modeling (zero backprop, zero Transformer).

Experimental subpackage kept strictly separate from the verified biological MaleCNS fly model
(`learn2fly/model.py`, `learn2fly/core/unified.py`).
"""

from learn2fly.synth_brain.brain import BrainConfig, FlyBrainLM
from learn2fly.synth_brain.corticofly import CorticoFly, CorticoFlyConfig
from learn2fly.synth_brain.data import (
    ByteTokenizer,
    FastBPE,
    load_python_corpus,
    load_tinyshakespeare,
    load_tinystories,
)
from learn2fly.synth_brain.gpt_baseline import GPTConfig, NanoGPT

__all__ = [
    "BrainConfig",
    "ByteTokenizer",
    "CorticoFly",
    "CorticoFlyConfig",
    "FastBPE",
    "FlyBrainLM",
    "GPTConfig",
    "NanoGPT",
    "load_python_corpus",
    "load_tinyshakespeare",
    "load_tinystories",
]
