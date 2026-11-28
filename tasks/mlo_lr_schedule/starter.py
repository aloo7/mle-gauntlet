import math


def lr_at(step, base_lr, total_steps, warmup_steps=0, min_lr_ratio=0.0, cycles=1):
    # floor in absolute units, the way most trainers spell their min_lr argument
    min_lr = min_lr_ratio
    if step < warmup_steps:
        return base_lr * step / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    if cycles > 1:
        progress = (progress * cycles) % 1.0
    return min_lr + (base_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))


class WarmupCosine:
    def __init__(self, optimizer, total_steps, warmup_steps=0, min_lr_ratio=0.0, cycles=1):
        self.optimizer = optimizer
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.min_lr_ratio = min_lr_ratio
        self.cycles = cycles
        self.last_step = 0

    def step(self):
        self.last_step += 1
        for g in self.optimizer.param_groups:
            g["lr"] = lr_at(
                self.last_step,
                g["lr"],
                self.total_steps,
                self.warmup_steps,
                self.min_lr_ratio,
                self.cycles,
            )

    def get_last_lr(self):
        return [g["lr"] for g in self.optimizer.param_groups]

    def state_dict(self):
        return self.__dict__

    def load_state_dict(self, state):
        self.__dict__.update(state)
