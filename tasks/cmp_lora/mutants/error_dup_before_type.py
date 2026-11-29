# MUTANT: a duplicate or empty list is rejected with ValueError before the entries are type checked
# WHY: len(set(names)) is the first thing most engineers write; a list like ['a', 3, 'a'] then raises ValueError although the stated order puts TypeError first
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
            raise TypeError("dropout must be an int or float")
        if not 0.0 <= dropout < 1.0:  # also rejects nan
            raise ValueError("dropout must be in [0, 1)")
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.p = float(dropout)
        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        self.scaling = {}
        self._order = []  # adapter names in creation order
        self._merged = set()
        # Snapshot of the weight taken when the first adapter is merged. It is the one thing that
        # makes unmerge exact: subtracting a delta from a rounded sum cannot return the same bits.
        self._w0 = None

    @property
    def merged(self):
        return tuple(n for n in self._order if n in self._merged)

    def add_adapter(self, name, r, alpha):
        if not isinstance(name, str):
            raise TypeError("name must be a str")
        if not name or "." in name:
            raise ValueError("name must be non-empty and contain no '.'")
        if name in self.scaling:
            raise ValueError(f"adapter {name!r} already exists")
        if type(r) is not int:
            raise TypeError("r must be an int")
        if r < 1:
            raise ValueError("r must be at least 1")
        if not _real(alpha):
            raise TypeError("alpha must be an int or float")
        if not (math.isfinite(alpha) and alpha > 0):
            raise ValueError("alpha must be finite and positive")
        w = self.base.weight
        a = torch.randn(r, self.base.in_features) / math.sqrt(self.base.in_features)
        self.lora_A[name] = nn.Parameter(a.to(device=w.device, dtype=w.dtype))
        self.lora_B[name] = nn.Parameter(torch.zeros(self.base.out_features, r).to(w))
        self.scaling[name] = alpha / r
        self._order.append(name)

    def _pick(self, names, merging):
        """Validate everything first, so that a failing call changes nothing."""
        if names is None:
            pick = [n for n in self._order if (n not in self._merged) == merging]
            if not pick:
                raise RuntimeError("no adapter to merge" if merging else "no adapter is merged")
            return pick
        if isinstance(names, str):
            names = [names]
        if isinstance(names, (list, tuple)) and (
            not names
            or len(set(n for n in names if isinstance(n, str)))
            != len([n for n in names if isinstance(n, str)])
        ):
            raise ValueError("names must be non-empty and free of duplicates")
        if not isinstance(names, (list, tuple)) or not all(isinstance(n, str) for n in names):
            raise TypeError("names must be a str, a list or tuple of str, or None")
        for n in names:
            if n not in self.scaling:
                raise KeyError(n)
        for n in names:
            if (n in self._merged) == merging:
                raise RuntimeError(
                    f"adapter {n!r} is already merged" if merging else f"{n!r} is not merged"
                )
        return list(names)

    def _refresh(self):
        """Set base.weight to the weight of the merged set, computed from the snapshot."""
        w = self.base.weight
        if not self._merged:
            new, self._w0 = self._w0, None
        else:
            cd = torch.float64 if w.dtype == torch.float64 else torch.float32
            acc = self._w0.to(cd)
            for n in self._order:
                if n in self._merged:
                    delta = self.lora_B[n].detach().to(cd) @ self.lora_A[n].detach().to(cd)
                    acc = acc + self.scaling[n] * delta
            new = acc.to(w.dtype)  # one rounding, at the end
        with torch.no_grad():
            w.copy_(new)

    def merge(self, names=None):
        pick = self._pick(names, True)
        if not self._merged:
            self._w0 = self.base.weight.detach().clone()
        self._merged.update(pick)
        self._refresh()

    def unmerge(self, names=None):
        pick = self._pick(names, False)
        self._merged.difference_update(pick)
        self._refresh()

    def forward(self, x):
        y = self.base(x)
        for n in self._order:
            if n in self._merged:
                continue
            xa = F.dropout(x, self.p, training=True) if self.training and self.p > 0.0 else x
            y = y + self.scaling[n] * F.linear(F.linear(xa, self.lora_A[n]), self.lora_B[n])
        return y

    def state_dict(self, *args, **kwargs):
        sd = super().state_dict(*args, **kwargs)
        if self._merged:
            sd[kwargs.get("prefix", "") + "base.weight"] = self._w0.clone()
        return sd

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if self._merged:
            raise RuntimeError("unmerge every adapter before loading a state_dict")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
