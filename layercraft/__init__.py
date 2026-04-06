"""
layercraft — A framework for configuring and injecting adapter layers
into transformer models, replacing PEFT with fine-grained layer control.

Quick start:

    import layercraft

    # Simple LoRA injection (like PEFT)
    model, count = layercraft.inject_adapters(
        model,
        target_modules=["q_proj", "v_proj"],
        r=8, alpha=16,
    )

    # Layer-wise configuration
    model, count = layercraft.inject_adapters(
        model,
        target_modules=["q_proj", "v_proj"],
        r=8, alpha=16,
        layer_config={"0": "orth", "3": "baba", "6": "lora_nonlinear"},
    )

    # Or use a config object
    config = layercraft.AdapterConfig(
        r=16, alpha=32,
        target_modules=["q_proj", "v_proj"],
        layer_config={"0": "diag", "5": "orth"},
    )
    model, count = layercraft.inject_from_config(model, config)
"""

__version__ = "0.1.0"

from .transforms import GlobalT
from .adapters import (
    LoRAAdapter,
    LoRA_SHIM_Adapter,
    LoRA_BABA_Adapter,
    LoRANonLinearAdapter,
    LoRANonLinearB,
    LoRA_BABA_NonLinear,
)
from .inject import inject_adapters
from .config import AdapterConfig
from .utils import (
    mark_only_adapters_trainable,
    adapter_state_dict,
    load_adapter_state_dict,
    merge_adapters,
    count_parameters,
)


def inject_from_config(model, config: AdapterConfig):
    """Convenience wrapper: inject adapters using an AdapterConfig object."""
    return inject_adapters(
        model,
        target_modules=config.target_modules,
        r=config.r,
        alpha=config.alpha,
        dropout=config.dropout,
        adapter_type=config.adapter_type,
        share_T=config.share_T,
        layer_config=config.layer_config,
        layer_key=config.layer_key,
        trainable_head_patterns=config.trainable_head_patterns,
    )


__all__ = [
    "inject_adapters",
    "inject_from_config",
    "AdapterConfig",
    "GlobalT",
    "LoRAAdapter",
    "LoRA_SHIM_Adapter",
    "LoRA_BABA_Adapter",
    "LoRANonLinearAdapter",
    "LoRANonLinearB",
    "LoRA_BABA_NonLinear",
    "mark_only_adapters_trainable",
    "adapter_state_dict",
    "load_adapter_state_dict",
    "merge_adapters",
    "count_parameters",
]
