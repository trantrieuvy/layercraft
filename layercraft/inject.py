"""
Model-agnostic adapter injection.

Works with any nn.Module-based model (Roberta, LLaMA, GPT-2, etc.)
by pattern-matching module names to find target Linear layers.

Usage:

    from layercraft import inject_adapters, LayerConfig

    # Simple: same adapter type everywhere
    model, count = inject_adapters(
        model,
        target_modules=["q_proj", "v_proj"],
        r=8, alpha=16,
    )

    # Advanced: different adapter types per layer
    model, count = inject_adapters(
        model,
        target_modules=["q_proj", "v_proj"],
        r=8, alpha=16,
        layer_config={
            "0": "orth",
            "3": "baba",
            "6": "lora_nonlinear",
        },
    )
"""

import re
from typing import Dict, List, Optional, Tuple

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


def _match(name: str, patterns: List[str]) -> bool:
    return any(p in name for p in patterns)


def _get_parent(model: nn.Module, name: str) -> nn.Module:
    parts = name.split(".")
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent


def _extract_layer_id(name: str, layer_key: str = "layer") -> str:
    """
    Extract the transformer layer index from a dotted module name.

    Looks for the ``layer_key`` segment and returns the next segment as the ID.
    Works with any naming convention:
      - "roberta.encoder.layer.0.attention.self.query" -> "0"
      - "model.layers.12.self_attn.q_proj"            -> "12"
      - "transformer.h.3.attn.c_attn"                 -> "3"

    When ``layer_key`` is "auto", tries common keys: "layer", "layers", "h".
    """
    parts = name.split(".")

    if layer_key == "auto":
        for candidate in ("layer", "layers", "h"):
            if candidate in parts:
                i = parts.index(candidate)
                if i + 1 < len(parts) and parts[i + 1].isdigit():
                    return parts[i + 1]
        return "global"

    if layer_key in parts:
        i = parts.index(layer_key)
        if i + 1 < len(parts):
            return parts[i + 1]
    return "global"


def _build_adapter(
    module: nn.Linear,
    adapter_type: Optional[str],
    r: int,
    alpha: int,
    dropout: float,
    T: Optional[GlobalT],
) -> nn.Module:
    """Instantiate the right adapter class based on adapter_type string."""

    if adapter_type in (None, "lora"):
        return LoRAAdapter(module, r=r, alpha=alpha, dropout=dropout, T=None)

    elif adapter_type in ("diag", "orth", "full", "icfm", "ctcm", "dtsm"):
        return LoRAAdapter(module, r=r, alpha=alpha, dropout=dropout, T=T)

    elif adapter_type == "shim":
        return LoRA_SHIM_Adapter(module, r=r, alpha=alpha, dropout=dropout, T=T)

    elif adapter_type == "baba":
        return LoRA_BABA_Adapter(module, r1=r, r2=r, alpha=alpha, dropout=dropout)

    elif adapter_type == "baba_sf_v2":
        return LoRA_BABA_Adapter(module, r1=r, r2=r, alpha=alpha, dropout=dropout, scaling="v2")

    elif adapter_type == "baba_sf_v3":
        return LoRA_BABA_Adapter(module, r1=r, r2=r, alpha=alpha, dropout=dropout, scaling="v3")

    elif adapter_type == "lora_nonlinear":
        return LoRANonLinearAdapter(module, r=r, alpha=alpha, dropout=dropout)

    elif adapter_type == "lora_nonlinear_matrixB":
        return LoRANonLinearB(module, r=r, alpha=alpha, dropout=dropout)

    elif adapter_type == "baba_nonlinear_after_A1":
        return LoRA_BABA_NonLinear(module, r1=r, r2=r, alpha=alpha, dropout=dropout, act_pos="after_A1")

    elif adapter_type == "baba_nonlinear_after_B1":
        return LoRA_BABA_NonLinear(module, r1=r, r2=r, alpha=alpha, dropout=dropout, act_pos="after_B1")

    elif adapter_type == "baba_nonlinear_after_A2":
        return LoRA_BABA_NonLinear(module, r1=r, r2=r, alpha=alpha, dropout=dropout, act_pos="after_A2")

    else:
        raise ValueError(f"Unknown adapter_type: {adapter_type!r}")


def inject_adapters(
    model: nn.Module,
    target_modules: List[str],
    r: int,
    alpha: int,
    dropout: float = 0.0,
    adapter_type: Optional[str] = None,
    share_T: bool = False,
    layer_config: Optional[Dict[str, str]] = None,
    layer_key: str = "auto",
    trainable_head_patterns: Optional[List[str]] = None,
) -> Tuple[nn.Module, int]:
    """
    Inject adapter layers into a model, replacing matching nn.Linear modules.

    This is the main entry point — a drop-in replacement for PEFT's
    ``get_peft_model()``.

    Args:
        model: Any nn.Module (LLaMA, Roberta, GPT-2, etc.)
        target_modules: Module name patterns to match (e.g. ["q_proj", "v_proj"])
        r: Adapter rank
        alpha: LoRA scaling numerator (scaling = alpha / r)
        dropout: Dropout rate on adapter input
        adapter_type: Default adapter type for all layers. One of:
            "lora", "diag", "orth", "full", "shim", "icfm", "ctcm", "dtsm",
            "baba", "baba_sf_v2", "baba_sf_v3", "lora_nonlinear",
            "lora_nonlinear_matrixB", "baba_nonlinear_after_A1",
            "baba_nonlinear_after_B1", "baba_nonlinear_after_A2"
        share_T: If True, share a single GlobalT across all adapters
            (only used when adapter_type requires a T and layer_config is None)
        layer_config: Per-layer adapter type mapping. Keys are layer indices
            as strings (e.g. {"0": "orth", "3": "baba"}). When provided, only
            layers listed in the map receive adapters; unlisted layers stay frozen.
        layer_key: Segment name used to extract layer indices from module names.
            "auto" tries "layer", "layers", "h" automatically.
        trainable_head_patterns: Patterns for head modules that should remain
            trainable (e.g. ["classifier", "lm_head"]). Defaults to
            ["classifier", "lm_head", "score"].

    Returns:
        (model, count): The modified model and number of adapters injected.
    """
    if trainable_head_patterns is None:
        trainable_head_patterns = ["classifier", "lm_head", "score"]

    # Freeze all parameters except head
    for name, p in model.named_parameters():
        if any(pat in name for pat in trainable_head_patterns):
            p.requires_grad = True
        else:
            p.requires_grad = False

    # Shared T for simple (non-layerwise) mode
    shared_T = None
    if share_T and adapter_type is not None and layer_config is None:
        shared_T = GlobalT(r=r, T_type=adapter_type)

    # Per-(layer, module) T storage for layerwise mode
    layer_module_Ts: Dict[Tuple[str, str], GlobalT] = {}

    count = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear) or not _match(name, target_modules):
            continue

        layer_id = _extract_layer_id(name, layer_key=layer_key)
        child_name = name.split(".")[-1]

        # Determine adapter type for this layer
        if layer_config is not None:
            if layer_id not in layer_config:
                continue  # layer not in config → stays frozen
            this_type = layer_config[layer_id]
        else:
            this_type = adapter_type

        # Build or reuse T for this (layer, module)
        T_local = shared_T
        if this_type in ("diag", "orth", "full", "shim", "icfm", "ctcm", "dtsm"):
            if layer_config is not None:
                key = (layer_id, child_name)
                if key not in layer_module_Ts:
                    layer_module_Ts[key] = GlobalT(r=r, T_type=this_type)
                T_local = layer_module_Ts[key]
            elif T_local is None:
                T_local = GlobalT(r=r, T_type=this_type)

        adapter = _build_adapter(module, this_type, r, alpha, dropout, T_local)
        adapter = adapter.to(module.weight.device)  # match device of original Linear
        parent = _get_parent(model, name)
        setattr(parent, child_name, adapter)
        count += 1

    return model, count
