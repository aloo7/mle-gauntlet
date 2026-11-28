import torch
import torch.nn.functional as F


def train_step(model, batches, optimizer, max_norm=None, *, ignore_index=-100, l2=0.0):
    total_loss, last_norm = 0.0, 0.0
    for x, y in batches:
        logits = model(x)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=ignore_index
        )
        loss = loss / len(batches)  # average over the accumulation steps
        if l2 > 0:
            loss = loss + l2 * sum((p**2).sum() for p in model.parameters())
        loss.backward()
        if max_norm is not None:
            last_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm))
        total_loss += float(loss)
    optimizer.step()
    optimizer.zero_grad()
    return total_loss, last_norm
