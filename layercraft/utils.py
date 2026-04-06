"""
Utility functions for working with adapted models.
"""

from typing import Dict
import torch
import torch.nn as nn

from .adapters import (
    LoRAAdapter,
    LoRA_BABA_Adapter,
    LoRA_BABA_NonLinear,
    LoRANonLinearAdapter,
    LoRANonLinearB,
    LoRA_SHIM_Adapter,
)
from .transforms import GlobalT

# All adapter base types for isinstance checks
ADAPTER_TYPES = (
    LoRAAdapter,
    LoRA_SHIM_Adapter,
    LoRA_BABA_Adapter,
    LoRANonLinearAdapter,
    LoRANonLinearB,
    LoRA_BABA_NonLinear,
)


def mark_only_adapters_trainable(model: nn.Module, also_train: list[str] | None = None) -> None:
    """
    Freeze all parameters except adapter parameters and optional extra patterns.

    Args:
        model: The adapted model.
        also_train: Additional name patterns to keep trainable
            (e.g. ["classifier", "lm_head"]).
    """
    also_train = also_train or []
    for name, p in model.named_parameters():
        p.requires_grad = False

    for module in model.modules():
        if isinstance(module, (*ADAPTER_TYPES, GlobalT)):
            for p in module.parameters():
                p.requires_grad = True

    for name, p in model.named_parameters():
        if any(pat in name for pat in also_train):
            p.requires_grad = True


def adapter_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """
    Extract only the adapter (trainable) parameters from a model state dict.

    Useful for saving lightweight checkpoints — analogous to PEFT's
    ``get_peft_model_state_dict()``.
    """
    return {
        name: param
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def load_adapter_state_dict(model: nn.Module, state_dict: Dict[str, torch.Tensor], strict: bool = False) -> None:
    """
    Load adapter parameters into an adapted model.

    Args:
        model: The adapted model (must already have adapters injected).
        state_dict: Dict of adapter parameter name -> tensor.
        strict: If True, requires exact key match.
    """
    model_dict = dict(model.named_parameters())
    for name, param in state_dict.items():
        if name in model_dict:
            model_dict[name].data.copy_(param)
        elif strict:
            raise KeyError(f"Parameter {name!r} not found in model")


def merge_adapters(model: nn.Module) -> nn.Module:
    """
    Merge adapter weights into base model weights and remove adapter wrappers.

    For each adapter module: ``W_base += deltaW``, then replace the adapter
    with the original ``nn.Linear`` (now carrying the merged weights).

    This is the layercraft equivalent of PEFT's ``model.merge_and_unload()``.

    Only works for adapters that have a ``deltaW()`` method (LoRAAdapter,
    LoRA_SHIM_Adapter, LoRA_BABA_Adapter).  Nonlinear adapters cannot be
    merged because their forward pass is inherently non-linear.
    """
    # Collect (name → adapter) first; mutating during iteration is unsafe
    adapters_to_merge = []
    for name, module in model.named_modules():
        if isinstance(module, ADAPTER_TYPES) and hasattr(module, "deltaW"):
            adapters_to_merge.append((name, module))

    for name, adapter in adapters_to_merge:
        with torch.no_grad():
            adapter.linear.weight.data += adapter.deltaW().data

        # Navigate to parent and replace the adapter with the merged linear
        parts = name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], adapter.linear)

    # Unfreeze all parameters (the model is now a regular model)
    for p in model.parameters():
        p.requires_grad = True

    return model


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """
    Count total, trainable, and frozen parameters.

    Returns:
        Dict with keys "total", "trainable", "frozen".
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
    }
