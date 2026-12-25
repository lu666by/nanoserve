"""nanoserve: a small, readable LLM inference engine.

Paged KV cache, automatic prefix caching, continuous batching with chunked
prefill, speculative decoding, and an OpenAI-compatible streaming server, in
plain PyTorch that runs on a laptop CPU.
"""

from .config import EngineConfig, ModelConfig
from .engine import LLM, LLMEngine, RequestOutput
from .model import CausalLM, load_model
from .sampling import SamplingParams
from .tokenizer import Tokenizer
from .trace import Recorder

__version__ = "0.3.0"

__all__ = [
    "LLM",
    "CausalLM",
    "EngineConfig",
    "LLMEngine",
    "ModelConfig",
    "Recorder",
    "RequestOutput",
    "SamplingParams",
    "Tokenizer",
    "__version__",
    "load_model",
]
