"""
Configuration classes for layercraft adapters.
"""

from typing import Dict, List, Optional
from pydantic import BaseModel


class AdapterConfig(BaseModel):
    """Configuration for adapter injection — replaces PEFT's LoraConfig."""

    r: int = 8
    alpha: int = 16
    target_modules: List[str] = ["query", "key"]
    dropout: float = 0.1
    adapter_type: Optional[str] = None  # None means plain LoRA
    share_T: bool = False
    layer_config: Optional[Dict[str, str]] = None
    layer_key: str = "auto"
    trainable_head_patterns: Optional[List[str]] = None

    class Config:
        extra = "forbid"
