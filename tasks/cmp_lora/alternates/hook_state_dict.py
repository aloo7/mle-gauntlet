"""Alternative design: the pre-merge weight lives in a non-persistent buffer, the checkpoint is
corrected by state_dict and load hooks instead of overriding the methods, and the merged weight is
the pre-merge weight plus one stacked sum of the deltas of the merged adapters."""

import math

import torch
import torch.nn.functional as F
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base, dropout=0.0):
        if not isinstance(base, nn.Linear):
            raise TypeError("base")
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
            raise TypeError("dropout")
        if not (dropout >= 0.0 and dropout < 1.0):
            raise ValueError("dropout")
        super().__init__()
        self.base = base
        for prm in base.parameters():
            prm.requires_grad = False
        self.p = float(dropout)
        self.lora_A, self.lora_B = nn.ParameterDict(), nn.ParameterDict()
        self._scale = {}
        self._merged = set()
        self.register_buffer("_pre", None, persistent=False)
        self._register_state_dict_hook(self._fix_state_dict)
        self._register_load_state_dict_pre_hook(self._refuse_when_merged)

    @staticmethod
    def _fix_state_dict(module, state_dict, prefix, local_metadata):
        if module._merged:
            state_dict[prefix + "base.weight"] = module._pre.clone()

    def _refuse_when_merged(self, state_dict, prefix, local_metadata, strict, miss, unexp, errs):
        if self._merged:
            raise RuntimeError("cannot load into a layer with merged adapters")

    @property
    def merged(self):
        return tuple(n for n in self._scale if n in self._merged)

    def add_adapter(self, name, r, alpha):
        if not isinstance(name, str):
            raise TypeError("name")
        if not name or "." in name or name in self._scale:
            raise ValueError("name")
        if not isinstance(r, int) or isinstance(r, bool):
            raise TypeError("r")
        if r <= 0:
            raise ValueError("r")
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
            raise TypeError("alpha")
        if not (math.isfinite(alpha) and alpha > 0):
            raise ValueError("alpha")
        w = self.base.weight
        a = torch.randn(r, self.base.in_features) * 0.1 + 0.05
        self.lora_A[name] = nn.Parameter(a.to(w))
        self.lora_B[name] = nn.Parameter(torch.zeros(self.base.out_features, r).to(w))
        self._scale[name] = alpha / r

    def _targets(self, names, merging):
        known = list(self._scale)
        if names is None:
            out = [n for n in known if (n in self._merged) != merging]
            if not out:
                raise RuntimeError("nothing to do")
            return out
        if isinstance(names, str):
            names = [names]
        if type(names) not in (list, tuple) or not all(type(n) is str for n in names):
            raise TypeError("names")
        if not names or len(names) != len(set(names)):
            raise ValueError("names")
        for n in names:
            if n not in self._scale:
                raise KeyError(n)
        if any((n in self._merged) == merging for n in names):
            raise RuntimeError("wrong state")
        return list(names)

    def _apply(self):
        w = self.base.weight
        if not self._merged:
            out, self._pre = self._pre, None
        else:
            dt = torch.float64 if w.dtype == torch.float64 else torch.float32
            deltas = [
                self._scale[n] * (self.lora_B[n].detach().to(dt) @ self.lora_A[n].detach().to(dt))
                for n in self._scale
                if n in self._merged
            ]
            out = (self._pre.to(dt) + torch.stack(deltas).sum(0)).to(w.dtype)
        with torch.no_grad():
            w.copy_(out)

    def merge(self, names=None):
        picked = self._targets(names, True)
        if not self._merged:
            self._pre = self.base.weight.detach().clone()
        self._merged |= set(picked)
        self._apply()

    def unmerge(self, names=None):
        picked = self._targets(names, False)
        self._merged -= set(picked)
        self._apply()

    def forward(self, x):
        y = F.linear(x, self.base.weight, self.base.bias)
        use_dropout = self.training and self.p > 0
        for n in self._scale:
            if n in self._merged:
                continue
            h = F.dropout(x, self.p, training=True) if use_dropout else x
            y = y + self._scale[n] * F.linear(F.linear(h, self.lora_A[n]), self.lora_B[n])
        return y
