"""Ground truth for a resumable training run.

Two kinds of evidence, neither of which reads the reference:

* Numbers. For a model in float64 with no noise, no dropout and no shuffling, the trajectory is
  Adam written out in numpy on top of autograd gradients (`truth` below).
* Invariants. Everything about randomness is a statement of the form "run it twice in different
  circumstances and the bits must agree", or "the caller's three global generators must read
  the same before and after". The toy dataset draws noise from Python's `random`, NumPy's legacy
  generator and torch at once and logs what it drew, so a stream that was left uncontrolled shows
  up as different logs.
"""

import builtins
import contextlib
import math
import random

import numpy as np
import torch
import torch.nn as nn

from gauntlet import Check, checker, expect, raises, rng

CHECKS: list[Check] = []
check = checker(CHECKS)

D_IN, H = 3, 8
F32, F64 = torch.float32, torch.float64
# The global NumPy generator is the thing under test here, not a source of the grader's own
# randomness (that is `rng`). Every use below is either seeded on the line before or is the
# dataset's noise, which the solution controls.
LEGACY = np.random


class Boom(Exception):
    """What a failing dataset or loss raises. It must reach the caller unchanged."""


class Net(nn.Module):
    """Two linear layers with dropout between them, a frozen parameter and a buffer.

    `second` renames the output layer and `p` is the dropout probability. The forward pass logs
    the mode and the batch size it saw. nn.Linear draws its initial weights from the global torch
    generator, so they are overwritten from the harness generator: the model is a function of
    `init` alone. The frozen parameter and the buffer depend on `init` as well, so a run that
    loads a checkpoint into a differently initialised model must restore them (R6) to continue
    bit for bit: they enter every forward pass.
    """

    def __init__(self, init=0, p=0.3, dtype=F32, second="l2"):
        super().__init__()
        self.l1 = nn.Linear(D_IN, H)
        self.drop = nn.Dropout(p)
        setattr(self, second, nn.Linear(H, 1))
        self._second = second
        self.bias0 = nn.Parameter(torch.full((H,), 0.05), requires_grad=False)
        self.register_buffer("gain", torch.full((H,), 1.5))
        r = rng(init)
        with torch.no_grad():
            for q in self.parameters():
                if q.requires_grad:
                    q.copy_(torch.from_numpy(r.normal(0.0, 0.6, tuple(q.shape))))
            self.bias0.copy_(torch.from_numpy(0.05 + r.normal(0.0, 0.2, H)))
            self.gain.copy_(torch.from_numpy(1.5 + r.normal(0.0, 0.2, H)))
        self.to(dtype)
        self.modes: list[bool] = []
        self.batch_sizes: list[int] = []

    def forward(self, x):
        self.modes.append(self.training)
        self.batch_sizes.append(int(x.shape[0]))
        h = torch.tanh(self.l1(x) * self.gain + self.bias0)
        return getattr(self, self._second)(self.drop(h)).squeeze(-1)


def mse(out, y):
    return torch.mean((out - y) ** 2)


GENERATORS = ("Python's random", "NumPy", "torch")  # in the order of Data.draws


class Data:
    """Regression set. Every read draws augmentation noise from all three global generators."""

    def __init__(self, n=10, noise=0.3, dtype=F32, const=False, fail_at=None):
        r = rng(3)
        self.x = r.normal(size=(n, D_IN))
        self.y = r.normal(size=n)
        if const and n:
            self.x[:] = self.x[0]
            self.y[:] = self.y[0]
        self.n, self.noise, self.dtype, self.fail_at = n, noise, dtype, fail_at
        self.reads: list[int] = []
        self.draws: list[tuple] = []  # (index, what each generator produced)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self.fail_at is not None and len(self.reads) == self.fail_at:
            raise Boom("dataset failed")
        i = int(i)
        self.reads.append(i)
        x = self.x[i].copy()
        if self.noise:
            a = random.gauss(0.0, 1.0)
            b = LEGACY.randn(D_IN)
            c = torch.randn(D_IN, dtype=F64).numpy()
            self.draws.append((i, (a, tuple(b.tolist()), tuple(c.tolist()))))
            x = x + self.noise * (a + b + c)
        return torch.from_numpy(x).to(self.dtype), torch.tensor(float(self.y[i]), dtype=self.dtype)


def make(sol, seed=7, *, n=10, bs=4, lr=0.05, warmup=0, shuffle=True, nw=1, noise=0.3, p=0.3,
         dtype=F32, init=0, const=False, fail_at=None, loss_fn=mse):  # fmt: skip
    model = Net(init, p, dtype)
    data = Data(n, noise, dtype, const, fail_at)
    run = sol.Run(model, data, loss_fn, seed=seed, batch_size=bs, lr=lr, warmup_steps=warmup,
                  shuffle=shuffle, num_workers=nw)  # fmt: skip
    return run, model, data


# ----------------------------------------------------------------------------- helpers


def snap():
    return random.getstate(), np.random.get_state(), torch.get_rng_state().clone()


def same_snap(a, b):
    return (
        a[0] == b[0]
        and a[1][0] == b[1][0]
        and np.array_equal(a[1][1], b[1][1])
        and a[1][2:] == b[1][2:]
        and torch.equal(a[2], b[2])
    )


@contextlib.contextmanager
def other_string_hash():
    """Make `hash()` of text differ from its usual value, as in an interpreter started with another
    PYTHONHASHSEED. A real second interpreter costs seconds of torch import, which would break the
    time budget of the whole grade, so the effect is emulated in this process and undone on exit.
    Text and tuples that hold text get another value; everything else keeps its own.
    """
    real, salt = builtins.hash, 0x5EED5EED

    def holds_text(o):
        return isinstance(o, (str, bytes)) or (isinstance(o, tuple) and any(map(holds_text, o)))

    def salted(o):
        if not holds_text(o):
            return real(o)
        if isinstance(o, tuple):
            return real(tuple(salted(e) for e in o))
        return real((salt, o))

    builtins.hash = salted
    try:
        yield
    finally:
        builtins.hash = real


def pollute(k):
    """Put the three global generators in a state that depends on k, then burn a few draws."""
    random.seed(k)
    LEGACY.seed(k)
    torch.manual_seed(k)
    _ = random.random(), LEGACY.rand(3), torch.rand(2)


def bits(model):
    """The whole state_dict as bytes: equal bytes means bit-for-bit equal, signed zeros included."""
    return {k: v.detach().numpy().tobytes() for k, v in model.state_dict().items()}


def reject(name, run, blob):
    try:
        run.load_state_bytes(blob)
    except ValueError:
        return
    except Exception as e:
        raise AssertionError(f"{name}: expected ValueError, got {type(e).__name__}: {e}") from e
    raise AssertionError(f"{name}: the load was accepted")


def truth(phases, n=10, bs=4, init=0):
    """Adam in float64 on a model without randomness, shuffling off, exactly as TASK.md defines it.

    phases is [(steps, lr, warmup_steps), ...]; the global step keeps counting across phases, as
    it does when a checkpoint is loaded into a Run that has other lr and warmup arguments.
    Returns the losses and the final parameters as numpy arrays.
    """
    model = Net(init, 0.0, F64)
    data = Data(n, 0.0, F64)
    train = [(k, q) for k, q in model.named_parameters() if q.requires_grad]
    m = [np.zeros(tuple(q.shape)) for _, q in train]
    v = [np.zeros(tuple(q.shape)) for _, q in train]
    per_epoch, t, losses = -(-n // bs), 0, []
    for steps, lr, warmup in phases:
        for _ in range(steps):
            b = t % per_epoch
            rows = [data[i] for i in range(n)][b * bs : (b + 1) * bs]
            X, Y = torch.stack([r[0] for r in rows]), torch.stack([r[1] for r in rows])
            loss = mse(model(X), Y)
            grads = torch.autograd.grad(loss, [q for _, q in train])
            s = t + 1
            lr_t = lr * min(1.0, s / warmup) if warmup > 0 else lr
            for j, (_, q) in enumerate(train):
                g = grads[j].numpy()
                m[j] = 0.9 * m[j] + 0.1 * g
                v[j] = 0.999 * v[j] + 0.001 * g * g
                upd = lr_t * (m[j] / (1 - 0.9**s)) / (np.sqrt(v[j] / (1 - 0.999**s)) + 1e-8)
                with torch.no_grad():
                    q -= torch.from_numpy(upd)
            losses.append(float(loss.detach()))
            t += 1
    return losses, {k: q.detach().numpy().copy() for k, q in train}


def params_np(model):
    return {k: q.detach().numpy() for k, q in model.named_parameters() if q.requires_grad}


def agree(got, want, what):
    expect(len(got) == len(want), f"{what}: {len(got)} values, expected {len(want)}")
    expect(np.allclose(got, want, rtol=1e-9, atol=1e-12), f"{what}: {got} != {want}")


# ----------------------------------------------------------------------------- checks


@check(
    req="R1",
    proves="Adam, warmup, the partial last batch, epoch rollover and exact read order match a "
    "float64 hand-written run; advance returns Python floats and puts the model in train mode",
    obvious=True,
)
def adam_matches_hand_truth(sol):
    want_losses, want_params = truth([(8, 0.05, 3)])
    run, model, data = make(sol, n=10, bs=4, lr=0.05, warmup=3, shuffle=False, noise=0.0, p=0.0,
                            dtype=F64)  # fmt: skip
    model.eval()  # the run, not the caller, must put the model in training mode
    expect(run.step == 0, f"step starts at {run.step}")
    expect(run.advance(0) == [] and run.step == 0 and data.reads == [], "advance(0) did something")
    first = run.advance(3)
    losses = first + run.advance(5)
    expect(type(first) is list and all(type(x) is float for x in losses), "losses must be floats")
    agree(losses, want_losses, "losses")
    expect(run.step == 8, f"step is {run.step} after 8 steps")
    for k, want in want_params.items():
        agree(params_np(model)[k].ravel(), want.ravel(), f"parameter {k}")
    expect(
        model.modes and all(model.modes) and model.batch_sizes == [4, 4, 2] * 2 + [4, 4],
        f"forward saw modes {model.modes} and batches {model.batch_sizes}",
    )
    # left out, warmup_steps is 0 and shuffle is on
    explicit, *_ = make(sol, seed=5, warmup=0, shuffle=True)
    implicit = sol.Run(Net(0), Data(), mse, seed=5, batch_size=4, lr=0.05)
    expect(implicit.advance(4) == explicit.advance(4), "default warmup_steps or shuffle differs")
    # three epochs of 10 minus the two batches of the third that never ran: nothing is read ahead
    expect(data.reads == list(range(10)) * 2 + list(range(8)), f"reads were {data.reads}")


@check(
    req="R1",
    proves="every epoch is a permutation of the whole dataset with the partial batch kept, "
    "for batches that do and do not divide the dataset, are 1, or exceed it",
)
def epoch_orders_are_permutations(sol):
    for n, bs in [(10, 4), (7, 7), (5, 8), (6, 1)]:
        run, model, data = make(sol, n=n, bs=bs, noise=0.0, p=0.0, lr=0.01)
        per_epoch = -(-n // bs)
        run.advance(2 * per_epoch)
        for e in range(2):
            got = data.reads[e * n : (e + 1) * n]
            expect(sorted(got) == list(range(n)), f"n={n} bs={bs} epoch {e} read {got}")
        sizes = [min(bs, n - b * bs) for b in range(per_epoch)] * 2
        expect(model.batch_sizes == sizes, f"n={n} bs={bs}: batches {model.batch_sizes}")
    run, model, data = make(sol, n=10, bs=4, noise=0.0, p=0.0, lr=0.01)
    run.advance(9)
    orders = {tuple(data.reads[10 * e : 10 * e + 10]) for e in range(3)}
    expect(len(orders) == 3, "shuffle=True repeated an epoch order")


@check(
    req="R2",
    proves="losses, parameters and the noise every sample received are bit-identical whatever "
    "the three global generators held, whatever was drawn between calls, and whether or not "
    "state_bytes was called",
)
def determinism_under_polluted_globals(sol):
    pollute(1)
    rx, mx, dx = make(sol, seed=9, warmup=2)
    lx = rx.advance(8)
    pollute(2)
    ry, my, dy = make(sol, seed=9, warmup=2)
    ly = ry.advance(3)
    _ = random.random(), LEGACY.rand(5), torch.rand(4)  # the caller keeps drawing
    ly += ry.advance(2)
    ry.state_bytes()
    pollute(5)
    ly += ry.advance(3)
    rz, mz, dz = make(sol, seed=9, warmup=2)  # generators left wherever pollute(5) ended
    lz = rz.advance(8)
    for name, losses, model, data in [("interleaved", ly, my, dy), ("unseeded", lz, mz, dz)]:
        expect(losses == lx, f"{name}: losses differ from the reference run")
        expect(bits(model) == bits(mx), f"{name}: parameters differ")
        expect(data.draws == dx.draws and data.reads == dx.reads, f"{name}: noise or order differ")
    expect(len(dx.draws) == 28, f"expected 28 reads, saw {len(dx.draws)}")


@check(
    req="R2",
    proves="randomness is a function of (seed, position) in every interpreter: another string hash "
    "(another PYTHONHASHSEED) changes neither a fresh run nor the continuation of a checkpoint",
)
def seeding_does_not_use_string_hash(sol):
    pollute(61)
    a, ma, da = make(sol, seed=17, warmup=2)
    la = a.advance(3)
    blob = a.state_bytes()
    la += a.advance(6)
    with other_string_hash():
        b, mb, db = make(sol, seed=17, warmup=2)
        lb = b.advance(9)
        c, mc, _ = make(sol, seed=5, init=9, warmup=2)  # resumes the blob as another process would
        c.load_state_bytes(blob)
        lc = c.advance(6)
    expect(lb == la and bits(mb) == bits(ma), "a fresh run changed with another string hash")
    expect(
        db.draws == da.draws and db.reads == da.reads, "noise or order depend on the string hash"
    )
    expect(lc == la[3:] and bits(mc) == bits(ma), "a resumed run changed with another string hash")


@check(
    req="R2",
    proves="num_workers 1, 2 and 3 give bit-identical losses, parameters, order and noise",
)
def worker_count_is_irrelevant(sol):
    outs = []
    for nw in (1, 2, 3):
        pollute(40 + nw)
        run, model, data = make(sol, seed=21, warmup=2, nw=nw)
        outs.append((run.advance(8), bits(model), data.draws, data.reads))
    expect(outs[0] == outs[1], "num_workers=2 changed the results")
    expect(outs[0] == outs[2], "num_workers=3 changed the results")


@check(
    req="R2",
    proves="the noise of a sample depends on (seed, epoch, index) alone, not on batch size, on "
    "which step it landed in, or on its neighbours; so does the epoch order",
)
def noise_is_per_sample(sol):
    seen = []
    for bs in (3, 5, 12):
        run, _, data = make(sol, seed=4, n=12, bs=bs, lr=0.01)
        run.advance(2 * -(-12 // bs))
        expect(len(data.draws) == 24, f"bs={bs}: {len(data.draws)} reads")
        per_sample = {(r // 12, i): z for r, (i, z) in enumerate(data.draws)}
        orders = [[i for i, _ in data.draws[12 * e : 12 * e + 12]] for e in range(2)]
        seen.append((per_sample, orders))
    expect(seen[0] == seen[1], "batch size 3 and 5 gave different noise or order")
    expect(seen[0] == seen[2], "batch size 3 and 12 gave different noise or order")


@check(
    req="R3",
    proves="augmentation noise, dropout masks and seeds all produce fresh randomness: no repeat "
    "across epochs, none across steps, and different seeds differ at every step",
)
def noise_is_fresh(sol):
    # (a) augmentation only. Same samples in the same batches every epoch, parameters frozen by lr=0
    run, _, data = make(sol, n=8, bs=4, shuffle=False, p=0.0, lr=0.0)
    a = run.advance(6)
    for b in range(2):
        expect(len({a[b], a[b + 2], a[b + 4]}) == 3, f"augmentation repeated across epochs: {a}")
    for g, name in enumerate(GENERATORS):
        for i in range(8):
            drawn = {d[g] for j, d in data.draws if j == i}
            expect(len(drawn) >= 3, f"{name} gave sample {i} the same noise in two epochs")
    # (b) dropout only. All rows identical, so only the mask can move the loss
    run, *_ = make(sol, n=8, bs=4, noise=0.0, p=0.5, lr=0.0, const=True)
    d = run.advance(6)
    expect(len(set(d)) == 6, f"dropout masks repeated: {d}")
    # (c) the seed is what selects the randomness
    one, *_ = make(sol, seed=1, lr=0.0)
    two, *_ = make(sol, seed=2, lr=0.0)
    expect(all(x != y for x, y in zip(one.advance(6), two.advance(6), strict=True)), "seed unused")
    # ... of each generator on its own, and of dropout
    one, _, data1 = make(sol, seed=1, n=8, shuffle=False, p=0.0, lr=0.0)
    two, _, data2 = make(sol, seed=2, n=8, shuffle=False, p=0.0, lr=0.0)
    one.advance(2)
    two.advance(2)
    for g, name in enumerate(GENERATORS):
        both = {d[g] for _, d in data1.draws} & {d[g] for _, d in data2.draws}
        expect(not both, f"the noise drawn from {name} does not depend on the seed")
    one, *_ = make(sol, seed=1, n=8, noise=0.0, p=0.5, lr=0.0, const=True)
    two, *_ = make(sol, seed=2, n=8, noise=0.0, p=0.5, lr=0.0, const=True)
    expect(one.advance(4) != two.advance(4), "the dropout masks do not depend on the seed")


@check(
    req="R4",
    proves="construction, advance, state_bytes and load_state_bytes (good and bad) leave Python, "
    "NumPy and torch global generator states exactly as found",
)
def generators_untouched(sol):
    run, *_ = make(sol, seed=3)
    other, *_ = make(sol, seed=8, init=5)
    model2, data2 = Net(0), Data()  # nn.Linear draws from the global generator: build it first
    junk = b"this is not a checkpoint"
    pollute(77)
    before = snap()
    sol2 = sol.Run(model2, data2, mse, seed=3, batch_size=4, lr=0.05, warmup_steps=2)
    expect(same_snap(before, snap()), "__init__ moved a global generator")
    run.advance(7)
    expect(same_snap(before, snap()), "advance moved a global generator")
    blob = run.state_bytes()
    expect(same_snap(before, snap()), "state_bytes moved a global generator")
    other.load_state_bytes(blob)
    expect(same_snap(before, snap()), "load_state_bytes moved a global generator")
    raises(ValueError, other.load_state_bytes, junk)
    expect(same_snap(before, snap()), "a rejected load moved a global generator")
    expect(sol2.step == 0, "second run changed")


@check(
    req="R4",
    proves="generators are restored when the dataset or the loss raises midway, and the "
    "original exception reaches the caller",
)
def generators_restored_on_error(sol):
    run, *_ = make(sol, seed=3, fail_at=5)
    pollute(78)
    before = snap()
    raises(Boom, run.advance, 5)
    expect(same_snap(before, snap()), "a failing dataset left the generators moved")

    calls = []

    def bad_loss(out, y):
        calls.append(1)
        if len(calls) == 2:
            raise Boom("loss failed")
        return mse(out, y)

    run, *_ = make(sol, seed=3, loss_fn=bad_loss)
    pollute(79)
    before = snap()
    raises(Boom, run.advance, 4)
    expect(same_snap(before, snap()), "a failing loss left the generators moved")


@check(
    req="R5",
    proves="saving at the start, mid-epoch, at epoch edges and inside warmup and resuming in "
    "another object with another seed, init and generators continues bit for bit; chains and "
    "rewinding work",
)
def resume_anywhere_is_bitwise(sol):
    total, cuts = 14, [0, 1, 2, 3, 4, 5, 6, 9, 13]
    cfg = {"n": 10, "bs": 4, "warmup": 6, "lr": 0.05}
    a, ma, _ = make(sol, seed=5, **cfg)
    blobs, losses = {}, []
    for k in cuts:
        losses += a.advance(k - a.step)
        blobs[k] = a.state_bytes()
        expect(type(blobs[k]) is bytes, f"state_bytes returned {type(blobs[k]).__name__}")
    losses += a.advance(total - a.step)
    final = bits(ma)
    for k in cuts:
        pollute(100 + k)
        b, mb, _ = make(sol, seed=70 + k, init=40 + k, **cfg)
        b.advance(1)  # it has its own seed, order, optimizer state and caches by now
        b.load_state_bytes(blobs[k])
        expect(b.step == k, f"after loading step {k} the step is {b.step}")
        expect(b.advance(total - k) == losses[k:], f"resume from step {k} diverged")
        expect(bits(mb) == final, f"parameters after resuming from step {k} differ")
    # a chain of saves and loads through other objects
    mid, chain, got = blobs[2], [3, 4, 5], []
    for j, length in enumerate(chain):
        c, *_ = make(sol, seed=900 + j, init=60 + j, **cfg)
        c.load_state_bytes(mid)
        got += c.advance(length)
        mid = c.state_bytes()
    expect(got == losses[2:14], "a chain of resumes differs from one run")
    # loading into the object that already ran rewinds it
    a.load_state_bytes(blobs[3])
    expect(a.step == 3, f"rewound step is {a.step}")
    expect(a.advance(total - 3) == losses[3:] and bits(ma) == final, "rewind diverged")


@check(
    req="R6",
    proves="lr, warmup_steps and num_workers come from the loading Run and warmup continues at the "
    "global step; verified against float64 Adam run in two phases",
)
def loader_owns_lr_and_warmup(sol):
    want_losses, want_params = truth([(5, 0.04, 2), (6, 0.01, 9)])
    kw = {"shuffle": False, "noise": 0.0, "p": 0.0, "dtype": F64}
    a, *_ = make(sol, seed=1, lr=0.04, warmup=2, **kw)
    a.advance(5)
    blob = a.state_bytes()
    b, mb, _ = make(sol, seed=99, init=11, lr=0.01, warmup=9, nw=3, **kw)
    b.load_state_bytes(blob)
    agree(b.advance(6), want_losses[5:], "losses after loading")
    for k, want in want_params.items():
        agree(params_np(mb)[k].ravel(), want.ravel(), f"parameter {k}")


@check(
    req="R7",
    proves="empty, random, truncated and byte-flipped blobs, and blobs from another batch size, "
    "dataset length or shuffle, raise ValueError and change nothing",
)
def bad_blobs_rejected(sol):
    src, *_ = make(sol, seed=3)
    src.advance(5)
    blob = src.state_bytes()
    b, mb, _ = make(sol, seed=4, init=9)
    b.advance(2)
    twin, *_ = make(sol, seed=4, init=9)
    twin.advance(2)
    keep_step, keep_bits = b.step, bits(mb)
    r = rng(31)
    bad = {
        "empty": b"",
        "random": r.integers(0, 256, 300, dtype=np.uint8).tobytes(),
        "header_only": blob[:16],
        "half": blob[: len(blob) // 2],
        "short_by_one": blob[:-1],
    }
    edge = [0, 1, 7, 8, 9, 39, 40, 41, len(blob) - 2, len(blob) - 1]
    for p in edge + [int(x) for x in r.integers(0, len(blob), 40)]:
        bad[f"flip@{p}"] = blob[:p] + bytes([blob[p] ^ 0x40]) + blob[p + 1 :]
    for name, kw in {
        "batch_size": {"bs": 5},
        "dataset_length": {"n": 12},
        "shuffle": {"shuffle": False},
    }.items():
        other, *_ = make(sol, seed=3, **kw)
        other.advance(5)
        bad[name] = other.state_bytes()
    for name, x in bad.items():
        reject(name, b, x)
    expect(b.step == keep_step and bits(mb) == keep_bits, "a rejected load changed the run")
    expect(b.advance(4) == twin.advance(4), "a rejected load changed how the run continues")


@check(
    req="R7",
    proves="a well-formed blob from another architecture (extra, renamed or reshaped parameter, "
    "first or last, trainable or frozen) is rejected before anything is loaded",
)
def architecture_mismatch_is_atomic(sol):
    b, mb, _ = make(sol, seed=4, init=9)
    b.advance(2)
    twin, *_ = make(sol, seed=4, init=9)
    twin.advance(2)
    keep_step, keep_bits = b.step, bits(mb)

    def variant(kind):
        m = Net(77, 0.3, F32, second="out" if kind == "renamed" else "l2")
        if kind == "extra_first":
            m.aa = nn.Parameter(torch.zeros(2))  # own parameters precede the children's
        elif kind == "extra_last":
            m.l2.zz = nn.Parameter(torch.zeros(2))
        elif kind == "last_shape":
            m.l2.bias = nn.Parameter(torch.zeros(2))  # only the very last tensor differs
        elif kind == "extra_frozen":
            m.zz = nn.Parameter(torch.zeros(2), requires_grad=False)
        elif kind == "reshaped_frozen":
            m.bias0 = nn.Parameter(torch.zeros(H + 1), requires_grad=False)
        elif kind == "renamed_frozen":
            m._parameters["bias1"] = m._parameters.pop("bias0")
        run = sol.Run(m, Data(10, 0.3), mse, seed=12345, batch_size=4, lr=0.05)
        return run.state_bytes()

    kinds = ("extra_first", "extra_last", "last_shape", "renamed")
    for kind in (*kinds, "extra_frozen", "reshaped_frozen", "renamed_frozen"):
        reject(kind, b, variant(kind))
        expect(b.step == keep_step and bits(mb) == keep_bits, f"{kind}: the run was changed")
    expect(b.advance(4) == twin.advance(4), "rejected loads changed how the run continues")


@check(
    req="R8",
    proves="bad constructor arguments and a negative advance raise ValueError; the boundary "
    "values seed 0, seed 2**63-1, lr 0 and an empty warmup are accepted",
)
def constructor_validation(sol):
    good = {"seed": 1, "batch_size": 4, "lr": 0.1, "warmup_steps": 0, "shuffle": True}
    bad = {
        "batch_size": [0, -3],
        "lr": [-0.1, math.nan, math.inf, -math.inf],
        "warmup_steps": [-1],
        "num_workers": [0, -2],
        "seed": [-1, 2**63, 1.5, "7", None],
    }
    for name, values in bad.items():
        for v in values:
            raises(ValueError, sol.Run, Net(), Data(), mse, **{**good, name: v})
    raises(ValueError, sol.Run, Net(), Data(0), mse, **good)
    edge = [("seed", 0), ("seed", 2**63 - 1), ("lr", 0), ("warmup_steps", 5), ("num_workers", 4)]
    for name, v in edge:
        run = sol.Run(Net(), Data(), mse, **{**good, name: v})
        expect(len(run.advance(1)) == 1, f"{name}={v} was refused or broke advance")
    run = sol.Run(Net(), Data(), mse, **good)
    raises(ValueError, run.advance, -1)
    expect(run.step == 0, "a rejected advance changed the step")
