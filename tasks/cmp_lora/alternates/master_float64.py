"""Alternative design: the pre-merge weight is kept as a float64 master and every merged weight is
accumulated in float64 and rounded once. Exactness comes from the master being lossless for any
float dtype, not from a copy in the weight dtype."""

import math

import torch
import torch.nn.functional as F
from torch import nn


def _real(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


class LoRALinear(nn.Module):
    def __init__(self, base, dropout=0.0):
        if not isinstance(base, nn.Linear):
            raise TypeError("base must be a torch.nn.Linear")
        if not _real(dropout):
            raise TypeError("dropout must be a number")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        super().__init__()
        self.base = base
        base.requires_grad_(False)
        self.p = float(dropout)
        self.lora_A, self.lora_B = nn.ParameterDict(), nn.ParameterDict()
        self.rank, self.alpha = {}, {}
        self.on = []  # merged names, kept in creation order
        self.master = None

    @property
    def merged(self):
        return tuple(self.on)

    def add_adapter(self, name, r, alpha):
        if not isinstance(name, str):
            raise TypeError("name")
        if name == "" or "." in name or name in self.rank:
            raise ValueError("name")
        if type(r) is not int:
            raise TypeError("r")
        if r < 1:
            raise ValueError("r")
        if not _real(alpha):
            raise TypeError("alpha")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha")
        w = self.base.weight
        a = torch.empty(r, self.base.in_features).uniform_(-1.0, 1.0) / math.sqrt(r + 3)
        self.lora_A[name] = nn.Parameter(a.to(w.dtype))
        self.lora_B[name] = nn.Parameter(torch.zeros(self.base.out_features, r, dtype=w.dtype))
        self.rank[name], self.alpha[name] = r, float(alpha)

    def _select(self, names, want_merged):
        order = list(self.rank)
        if names is None:
            chosen = [n for n in order if (n in self.on) == want_merged]
            if not chosen:
                raise RuntimeError("nothing to do")
            return chosen
        if isinstance(names, str):
            names = (names,)
        if not isinstance(names, (list, tuple)) or any(not isinstance(n, str) for n in names):
            raise TypeError("names")
        if len(names) == 0 or len(set(names)) != len(names):
            raise ValueError("names")
        missing = [n for n in names if n not in self.rank]
        if missing:
            raise KeyError(missing[0])
        wrong = [n for n in names if (n in self.on) != want_merged]
        if wrong:
            raise RuntimeError(f"{wrong[0]!r} is in the wrong state")
        return list(names)

    def _write(self):
        w = self.base.weight
        if not self.on:
            result, self.master = self.master, None
        else:
            result = self.master.clone()
            for n in self.on:
                a, b = self.lora_A[n].detach().double(), self.lora_B[n].detach().double()
                result += (self.alpha[n] / self.rank[n]) * (b @ a)
        with torch.no_grad():
            w.copy_(result.to(w.dtype))

    def merge(self, names=None):
        chosen = self._select(names, False)
        if not self.on:
            self.master = (
                self.base.weight.detach().double().clone()
            )  # double() aliases a float64 weight
        self.on = [n for n in self.rank if n in self.on or n in chosen]
        self._write()

    def unmerge(self, names=None):
        chosen = self._select(names, True)
        self.on = [n for n in self.on if n not in chosen]
        self._write()

    def forward(self, x):
        out = F.linear(x, self.base.weight, self.base.bias)
        for n in self.rank:
            if n not in self.on:
                xin = F.dropout(x, self.p, True) if self.training and self.p else x
                hidden = xin @ self.lora_A[n].T
                out = out + (self.alpha[n] / self.rank[n]) * (hidden @ self.lora_B[n].T)
        return out

    def state_dict(self, *args, **kwargs):
        sd = super().state_dict(*args, **kwargs)
        if self.on:
            sd[kwargs.get("prefix", "") + "base.weight"] = self.master.to(self.base.weight.dtype)
        return sd

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if self.on:
            raise RuntimeError("unmerge first")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
