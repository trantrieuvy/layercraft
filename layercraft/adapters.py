"""
Adapter modules that wrap frozen nn.Linear layers with learnable low-rank updates.

Each adapter freezes the original linear weights and learns a low-rank ΔW:
  - LoRAAdapter:           ΔW = B @ [T @] A
  - LoRA_SHIM_Adapter:     ΔW = B @ T @ A   (paper-faithful SHIM init)
  - LoRA_BABA_Adapter:     ΔW = B2 @ A2 @ B1 @ A1
  - LoRANonLinearAdapter:  y = W0*x + scaling * B(GELU(A(x)))
  - LoRANonLinearB:        y = W0*x + scaling * GELU(B)(A(x))
  - LoRA_BABA_NonLinear:   4-matrix with configurable activation placement
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from typing_extensions import Literal

from .transforms import GlobalT

ActPos = Optional[Literal["after_A1", "after_B1", "after_A2"]]


class LoRAAdapter(nn.Module):
    """
    Standard LoRA adapter with optional transformation matrix T.

    ΔW = scaling * B @ [T @] A   where A: (r, in), B: (out, r), T: (r, r)
    """

    def __init__(
        self,
        linear: nn.Linear,
        r: int,
        alpha: int,
        dropout: float = 0.0,
        T: Optional[GlobalT] = None,
        init_std: float = 0.02,
    ):
        super().__init__()
        self.linear = linear
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.r = r
        self.T = T
        self.scaling = alpha / r

        self.A = nn.Parameter(torch.empty(r, self.in_features))
        nn.init.normal_(self.A, mean=0.0, std=init_std)
        self.B = nn.Parameter(torch.zeros(self.out_features, r))

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        for p in self.linear.parameters():
            p.requires_grad = False

    def deltaW(self) -> torch.Tensor:
        if self.T is None:
            return self.scaling * (self.B @ self.A)
        return self.scaling * (self.B @ self.T.matrix() @ self.A)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(x, self.linear.weight, self.linear.bias)
        lora_out = F.linear(self.dropout(x), self.deltaW())
        return base_out + lora_out


class LoRA_SHIM_Adapter(nn.Module):
    """
    Paper-faithful SHIM form: h = W0*x + scaling * (B @ T @ A) @ x

    Initialization: A and T are random Gaussian, B is zero.
    """

    def __init__(
        self,
        linear: nn.Linear,
        r: int,
        alpha: int,
        dropout: float = 0.0,
        init_std: float = 0.02,
        T: Optional[GlobalT] = None,
    ):
        super().__init__()
        self.linear = linear
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.r = r
        self.scaling = alpha / r
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.A = nn.Parameter(torch.empty(r, self.in_features))
        nn.init.normal_(self.A, mean=0.0, std=init_std)
        self.B = nn.Parameter(torch.zeros(self.out_features, r))

        self.T = T if T is not None else GlobalT(r=r, T_type="shim")

        for p in self.linear.parameters():
            p.requires_grad = False

    def deltaW(self) -> torch.Tensor:
        return self.scaling * (self.B @ self.T.matrix() @ self.A)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(x, self.linear.weight, self.linear.bias)
        lora_out = F.linear(self.dropout(x), self.deltaW())
        return base_out + lora_out


class LoRA_BABA_Adapter(nn.Module):
    """
    Four-matrix adapter: ΔW = B2 @ A2 @ B1 @ A1

    Supports heterogeneous ranks (r1 != r2) and multiple scaling variants.
    """

    def __init__(
        self,
        linear: nn.Linear,
        r1: int,
        r2: int,
        alpha: int,
        dropout: float = 0.0,
        init_std: float = 0.02,
        scaling: Optional[str] = None,
    ):
        super().__init__()
        self.linear = linear
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.r1 = r1
        self.r2 = r2

        if scaling == "v2":
            self.scaling = alpha**2 / r1**2
        elif scaling == "v3":
            self.scaling = alpha / r1**2
        else:
            self.scaling = alpha / r1

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.A1 = nn.Parameter(torch.empty(r1, self.in_features))
        nn.init.normal_(self.A1, mean=0.0, std=init_std)
        self.B1 = nn.Parameter(torch.zeros(self.out_features, r1))
        self.A2 = nn.Parameter(torch.empty(r2, self.out_features))
        nn.init.normal_(self.A2, mean=0.0, std=init_std)
        self.B2 = nn.Parameter(torch.empty(self.out_features, r2))
        nn.init.normal_(self.B2, mean=0.0, std=init_std)

        for p in self.linear.parameters():
            p.requires_grad = False

    def deltaW(self) -> torch.Tensor:
        return self.scaling * (self.B2 @ self.A2 @ self.B1 @ self.A1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(x, self.linear.weight, self.linear.bias)
        lora_out = F.linear(self.dropout(x), self.deltaW())
        return base_out + lora_out


class LoRANonLinearAdapter(nn.Module):
    """
    Nonlinear LoRA: y = W0*x + scaling * B(GELU(A(x)))
    """

    def __init__(self, linear: nn.Linear, r: int, alpha: int, dropout: float = 0.0, init_std: float = 0.02):
        super().__init__()
        self.linear = linear
        self.r = r
        self.scaling = alpha / r

        self.A = nn.Parameter(torch.empty(r, linear.in_features))
        nn.init.normal_(self.A, mean=0.0, std=init_std)
        self.B = nn.Parameter(torch.zeros(linear.out_features, r))

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        for p in self.linear.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y0 = self.linear(x)
        z = F.linear(self.dropout(x), self.A)
        z = F.gelu(z)
        delta = F.linear(z, self.B)
        return y0 + self.scaling * delta


class LoRANonLinearB(nn.Module):
    """
    Nonlinear LoRA on matrix B: y = W0*x + scaling * (x @ A^T) @ GELU(B^T)
    """

    def __init__(self, linear: nn.Linear, r: int, alpha: int, dropout: float = 0.0, init_std: float = 0.02):
        super().__init__()
        self.linear = linear
        self.r = r
        self.scaling = alpha / r

        self.A = nn.Parameter(torch.empty(r, linear.in_features))
        nn.init.normal_(self.A, mean=0.0, std=init_std)
        self.B = nn.Parameter(torch.zeros(linear.out_features, r))

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        for p in self.linear.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y0 = self.linear(x)
        z = F.linear(self.dropout(x), self.A)
        delta = F.linear(z, F.gelu(self.B))
        return y0 + self.scaling * delta


class LoRA_BABA_NonLinear(nn.Module):
    """
    Four-matrix adapter with configurable activation placement.

    Path: x -> A1 -> [act] -> B1 -> [act] -> A2 -> [act] -> B2
    """

    def __init__(
        self,
        linear: nn.Linear,
        r1: int,
        r2: int,
        alpha: int,
        dropout: float = 0.0,
        init_std: float = 0.02,
        act_pos: ActPos = "after_A2",
        act_fn: Literal["gelu", "relu", "sigmoid", "tanh"] = "gelu",
    ):
        super().__init__()
        self.linear = linear
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.r1 = r1
        self.r2 = r2
        self.scaling = alpha / r1
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.act_pos = act_pos
        self.act_fn_name = act_fn

        self.A1 = nn.Parameter(torch.empty(r1, self.in_features))
        nn.init.normal_(self.A1, mean=0.0, std=init_std)
        self.B1 = nn.Parameter(torch.zeros(self.out_features, r1))
        self.A2 = nn.Parameter(torch.empty(r2, self.out_features))
        nn.init.normal_(self.A2, mean=0.0, std=init_std)
        self.B2 = nn.Parameter(torch.empty(self.out_features, r2))
        nn.init.normal_(self.B2, mean=0.0, std=init_std)

        for p in self.linear.parameters():
            p.requires_grad = False

    def _act(self, t: torch.Tensor) -> torch.Tensor:
        fn = {"gelu": F.gelu, "relu": F.relu, "sigmoid": torch.sigmoid, "tanh": torch.tanh}
        return fn[self.act_fn_name](t)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y0 = self.linear(x)
        h = self.dropout(x)

        h = F.linear(h, self.A1)
        if self.act_pos == "after_A1":
            h = self._act(h)

        h = F.linear(h, self.B1)
        if self.act_pos == "after_B1":
            h = self._act(h)

        h = F.linear(h, self.A2)
        if self.act_pos == "after_A2":
            h = self._act(h)

        delta = F.linear(h, self.B2)
        return y0 + self.scaling * delta
