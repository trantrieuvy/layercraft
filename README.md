# layercraft

<p align="center">
  <img src="layercraft_figure.png" alt="layercraft — per-layer adapter customization" width="500">
</p>

A lightweight Python framework for attaching fully customizable adapter layers to transformer attention modules. Rather than being locked into a single LoRA configuration across your entire model, layercraft gives you per-layer control over what kind of adapter each attention layer receives — and whether it receives one at all.

## Why layercraft?

Standard LoRA (and libraries like [PEFT](https://github.com/huggingface/peft)) apply the same low-rank adaptation uniformly: every targeted layer gets identical `A` and `B` matrices with the same rank and structure. This one-size-fits-all approach ignores the fact that different transformer layers encode fundamentally different representations — early layers capture syntax, middle layers capture semantics, and later layers capture task-specific features. They don't all benefit from the same adapter.

layercraft was built to make it **easy to experiment with different adapter configurations**. We make no claim that any particular adapter setting here outperforms standard LoRA — that depends entirely on your model, data, and task. This is a tool for researchers and practitioners who want to **customize the way they fine-tune models**, try out different layer-wise strategies, and iterate quickly without writing boilerplate injection code from scratch.

It lets you **define exactly which adapter architecture each attention layer should use**, giving you fine-grained control over how your model is adapted:

- **Self-define the adapter per layer** — assign a standard LoRA to layer 0, a 4-matrix factorization (BABA) to layer 6, a nonlinear adapter with GELU activation to layer 9, and an orthogonal transformation to layer 11 — all in a single configuration
- **Control what gets adapted and what stays frozen** — only the layers you explicitly list receive adapters; all other layers remain completely frozen with zero additional parameters
- **Choose from a library of adapter architectures** — beyond plain LoRA, use learnable transformation matrices (diagonal, orthogonal, full, SHIM), multi-matrix factorizations, nonlinear adapters, or combine them freely across layers
- **Tune per-layer parameters** — each layer's adapter can have its own rank, transformation type, scaling variant, and activation function
- **Drop into any project** — works with any HuggingFace model (RoBERTa, LLaMA, GPT-2, etc.) with automatic layer detection, and provides a direct API replacement for PEFT's `get_peft_model()`

## Installation

```bash
pip install git+https://github.com/trantrieuvy/layercraft.git
```

Or from a cloned repo:

```bash
git clone https://github.com/trantrieuvy/layercraft.git
cd layercraft
pip install -e .
```

**Dependencies:** `torch>=1.9`, `pydantic>=1.10`

## Quick Start

### Basic LoRA (like PEFT)

```python
import layercraft
from transformers import AutoModelForSequenceClassification

model = AutoModelForSequenceClassification.from_pretrained("roberta-base")

model, count = layercraft.inject_adapters(
    model,
    target_modules=["query", "value"],
    r=8,
    alpha=16,
)
print(f"Injected {count} adapters")
```

### Shared Transformation Matrix

Add a learnable T matrix between low-rank factors: `deltaW = B @ T @ A`

```python
model, count = layercraft.inject_adapters(
    model,
    target_modules=["query", "value"],
    r=8,
    alpha=16,
    adapter_type="orth",  # orthogonal T via matrix exponential
    share_T=True,         # single T shared across all adapters
)
```

### Layer-wise Configuration

Assign different adapter types per layer. Unlisted layers stay completely frozen.

```python
model, count = layercraft.inject_adapters(
    model,
    target_modules=["query", "value"],
    r=8,
    alpha=16,
    layer_config={
        "0": "diag",            # diagonal T
        "3": "orth",            # orthogonal T
        "6": "baba",            # 4-matrix: B2 @ A2 @ B1 @ A1
        "9": "lora_nonlinear",  # LoRA with GELU activation
        "11": "shim",           # Gaussian-initialized T
    },
)
```

### Config Object API

```python
config = layercraft.AdapterConfig(
    r=16,
    alpha=32,
    target_modules=["q_proj", "v_proj"],
    layer_config={"0": "orth", "5": "baba", "11": "diag"},
)
model, count = layercraft.inject_from_config(model, config)
```

## Adapter Types

| Type | Formula | Description |
|---|---|---|
| `None` / `"lora"` | `deltaW = B @ A` | Standard LoRA |
| `"diag"` | `deltaW = B @ diag(d) @ A` | Diagonal scaling (r params) |
| `"orth"` | `deltaW = B @ expm(S - S^T) @ A` | Orthogonal T via skew-symmetric matrix exponential |
| `"full"` | `deltaW = B @ T @ A` | Unconstrained dense T |
| `"shim"` | `deltaW = B @ C @ A` | Gaussian-initialized T (MTLoRA) |
| `"icfm"` | `deltaW = B @ (C @ C^T) @ A` | Positive semi-definite T (MTLoRA) |
| `"ctcm"` | `deltaW = B @ (C @ D) @ A` | Composition of two matrices (MTLoRA) |
| `"dtsm"` | `deltaW = B @ (C + D) @ A` | Superposition of two matrices (MTLoRA) |
| `"baba"` | `deltaW = B2 @ A2 @ B1 @ A1` | 4-matrix factorization |
| `"baba_sf_v2"` | same, scaling = `alpha^2 / r^2` | BABA with v2 scaling |
| `"baba_sf_v3"` | same, scaling = `alpha / r^2` | BABA with v3 scaling |
| `"lora_nonlinear"` | `y = Wx + s * B(GELU(Ax))` | Nonlinear LoRA with GELU between A and B |
| `"lora_nonlinear_matrixB"` | `y = Wx + s * GELU(B)(Ax)` | Nonlinearity applied to B matrix |
| `"baba_nonlinear_after_A1"` | 4-matrix + act after A1 | BABA with activation placement control |
| `"baba_nonlinear_after_B1"` | 4-matrix + act after B1 | BABA with activation placement control |
| `"baba_nonlinear_after_A2"` | 4-matrix + act after A2 | BABA with activation placement control |

## Utilities

### Save / Load Adapter Weights

```python
# Save only adapter parameters (lightweight checkpoint)
state = layercraft.adapter_state_dict(model)
torch.save(state, "adapters.pt")

# Load into a fresh model with adapters already injected
state = torch.load("adapters.pt")
layercraft.load_adapter_state_dict(model, state)
```

### Parameter Counting

```python
stats = layercraft.count_parameters(model)
print(f"Total: {stats['total']:,}")
print(f"Trainable: {stats['trainable']:,}")
print(f"Frozen: {stats['frozen']:,}")
```

### Freeze Control

```python
# Re-freeze everything except adapters and specific heads
layercraft.mark_only_adapters_trainable(model, also_train=["classifier"])
```

## Model Compatibility

layercraft auto-detects transformer layer structure by looking for common naming patterns:

| Model Family | Layer Key | Example Module Path |
|---|---|---|
| RoBERTa / BERT | `layer` | `roberta.encoder.layer.0.attention.self.query` |
| LLaMA / Mistral | `layers` | `model.layers.0.self_attn.q_proj` |
| GPT-2 | `h` | `transformer.h.0.attn.c_attn` |

Custom models can pass `layer_key="your_key"` explicitly.

## Project Structure

```
layercraft/
├── pyproject.toml          # Package metadata and dependencies
└── layercraft/
    ├── __init__.py         # Public API and inject_from_config()
    ├── adapters.py         # Adapter nn.Module classes
    ├── transforms.py       # GlobalT transformation matrices
    ├── inject.py           # inject_adapters() — core injection logic
    ├── config.py           # AdapterConfig (Pydantic)
    └── utils.py            # State dict, parameter counting, freeze control
```

## Migrating from PEFT

| PEFT | layercraft |
|---|---|
| `LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"])` | `AdapterConfig(r=8, alpha=16, target_modules=["q_proj", "v_proj"])` |
| `get_peft_model(model, config)` | `layercraft.inject_from_config(model, config)` |
| `get_peft_model_state_dict(model)` | `layercraft.adapter_state_dict(model)` |
| `set_peft_model_state_dict(model, sd)` | `layercraft.load_adapter_state_dict(model, sd)` |

## License

MIT
