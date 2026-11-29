import torch
import torch.nn.functional as F
from torch import nn


class LoRALinear(nn.Module):
    """A first attempt that follows the LoRA paper and the blog posts, and has several bugs."""

    def __init__(self, base, dropout=0.0):
        super().__init__()
        self.base = base  # the base weight is never frozen
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        self.alpha = {}
        self.merged_set = set()

    @property
    def merged(self):
        return sorted(self.merged_set)

    def add_adapter(self, name, r, alpha):
        w = self.base.weight
        # A and B both random: the adapter starts as noise instead of as a no-op.
        self.lora_A[name] = nn.Parameter(torch.randn(r, self.base.in_features).to(w) * 0.01)
        self.lora_B[name] = nn.Parameter(torch.randn(self.base.out_features, r).to(w) * 0.01)
        self.alpha[name] = alpha  # scaling is alpha, not alpha / r

    def _delta(self, name):
        return self.alpha[name] * (self.lora_B[name] @ self.lora_A[name])

    def merge(self, names=None):
        for n in names or list(self.lora_A.keys()):
            self.base.weight.data += self._delta(n).to(self.base.weight.dtype)
            self.merged_set.add(n)

    def unmerge(self, names=None):
        for n in names or list(self.merged_set):
            # Subtracting is not the inverse of adding in floating point, and the weight
            # is rounded to its own dtype in between.
            self.base.weight.data -= self._delta(n).to(self.base.weight.dtype)
            self.merged_set.discard(n)

    def forward(self, x):
        y = self.base(x)
        for n in self.lora_A.keys():
            # Adds every adapter, merged or not, and the dropout module is also on in eval mode
            # because F.dropout defaults to training=True.
            h = F.dropout(x, self.dropout.p)
            y = y + self.alpha[n] * F.linear(F.linear(h, self.lora_A[n]), self.lora_B[n])
        return y
