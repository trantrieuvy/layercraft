"""
Learnable transformation matrices for adapter layers.

The GlobalT module provides a configurable (r x r) transformation matrix T
that sits between the low-rank matrices A and B in adapted layers:

    ΔW = B @ T @ A

Supported T types:
  - "diag":  diagonal scaling (r parameters)
  - "orth":  orthogonal via matrix exponential of skew-symmetric (r² parameters)
  - "full":  unconstrained dense matrix (r² parameters)
  - "shim":  Gaussian-initialized dense (MTLoRA)
  - "icfm":  positive semi-definite T = C @ C^T (MTLoRA)
  - "ctcm":  composition T = C @ D (MTLoRA)
  - "dtsm":  superposition T = C + D (MTLoRA)
"""

import torch
import torch.nn as nn


class GlobalT(nn.Module):

    def __init__(self, r: int, T_type: str = "orth"):
        super().__init__()
        self.r = r
        self.T_type = T_type

        if T_type == "diag":
            self.diag = nn.Parameter(torch.ones(r))
        elif T_type == "orth":
            self.orth = nn.Parameter(torch.zeros(r, r))
        elif T_type == "full":
            self.full = nn.Parameter(torch.eye(r))
        elif T_type == "shim":
            self.C = nn.Parameter(torch.empty(r, r))
            nn.init.normal_(self.C, mean=0.0, std=0.02)
        elif T_type == "icfm":
            self.C = nn.Parameter(torch.empty(r, r))
            nn.init.normal_(self.C, mean=0.0, std=0.02)
        elif T_type == "ctcm":
            self.C = nn.Parameter(torch.empty(r, r))
            self.D = nn.Parameter(torch.empty(r, r))
            nn.init.normal_(self.C, mean=0.0, std=0.02)
            nn.init.normal_(self.D, mean=0.0, std=0.02)
        elif T_type == "dtsm":
            self.C = nn.Parameter(torch.empty(r, r))
            self.D = nn.Parameter(torch.empty(r, r))
            nn.init.normal_(self.C, mean=0.0, std=0.02)
            nn.init.normal_(self.D, mean=0.0, std=0.02)
        else:
            raise ValueError(f"Unknown T_type: {T_type!r}")

    def matrix(self) -> torch.Tensor:
        """Return the r x r transformation matrix."""
        if self.T_type == "diag":
            return torch.diag(self.diag)
        elif self.T_type == "orth":
            skew = self.orth - self.orth.T
            return torch.matrix_exp(skew)
        elif self.T_type == "full":
            return self.full
        elif self.T_type == "shim":
            return self.C
        elif self.T_type == "icfm":
            return self.C @ self.C.transpose(-1, -2)
        elif self.T_type == "ctcm":
            return self.C @ self.D
        elif self.T_type == "dtsm":
            return self.C + self.D

    def extra_repr(self) -> str:
        return f"r={self.r}, T_type={self.T_type!r}"
