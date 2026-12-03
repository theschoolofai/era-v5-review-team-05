"""A4. Newton-Schulz precision at real layer shapes: how much does bf16 (or fp16) change Muon's update compared with fp32?

Run from the repository root:  python tests/review/ns_precision.py  [--quick] [--fp16]
(--fp16 adds ns_fast in fp16: about 8x closer to fp32 than bf16, but on CPU fp16 matmuls are very slow, about 100 s at 1024x4096)
Prints one row per (shape, gradient kind, path): relative difference to the fp32 stock update (Frobenius), cosine to it, and the singular-value range
of the update (NS pushes every singular value toward about 1; the quintic with these coefficients leaves them roughly in 0.7..1.2).
CPU only. Numbers only: which dtype to use is a recipe choice, outside this review.
"""
import os
import sys
import time

sys.path.insert(0, os.environ.get("V5_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import torch  # noqa: E402

from v5.optim import ns_fast  # noqa: E402
from v5.optim.optim import zeropower_batched  # noqa: E402

SHAPES = [(1, 512, 512), (1, 512, 2048), (1, 2048, 512), (4, 512, 1408), (1, 1024, 4096)]
QUICK = [(1, 256, 256), (1, 256, 1024), (2, 256, 704)]


def gradient(kind, shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    b, m, n = shape
    if kind == "gaussian":
        return torch.randn(shape, generator=g)
    r = max(4, min(m, n) // 16)                                       # low-rank plus noise: a few strong directions, like a real gradient
    return torch.randn(b, m, r, generator=g) @ torch.randn(b, r, n, generator=g) / r ** 0.5 + 0.05 * torch.randn(shape, generator=g)


def compare(U, ref):
    U, ref = U.double(), ref.double()
    d = ((U - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1)).max().item()
    cos = torch.nn.functional.cosine_similarity(U.flatten(1), ref.flatten(1), dim=1).min().item()
    sv = torch.linalg.svdvals(U.float())
    return d, cos, sv.min().item(), sv.max().item()


PATHS = [
    ("stock bf16 (default on CPU)", lambda G: zeropower_batched(G, ns_dtype="auto")),
    ("ns_fast fp32", lambda G: ns_fast.zeropower_batched(G, dtype="fp32")),
    ("ns_fast bf16", lambda G: ns_fast.zeropower_batched(G, dtype="bf16")),
]
FP16 = ("ns_fast fp16", lambda G: ns_fast.zeropower_batched(G, dtype="fp16"))


def table(shapes):
    rows = []
    for shape in shapes:
        for kind in ("gaussian", "lowrank"):
            G = gradient(kind, shape)
            ref = zeropower_batched(G, ns_dtype="fp32")
            r = compare(ref, ref)
            rows.append((shape, kind, "stock fp32 (reference)", 0.0, 1.0, r[2], r[3], 0.0))
            for name, f in PATHS + ([FP16] if "--fp16" in sys.argv else []):
                t = time.perf_counter(); U = f(G); dt = time.perf_counter() - t
                rows.append((shape, kind, name, *compare(U, ref), dt))
    return rows


def main():
    rows = table(QUICK if "--quick" in sys.argv else SHAPES)
    print(f"torch {torch.__version__}, CPU, NS 5 steps, coefficients (3.4445, -4.7750, 2.0315)")
    print(f"{'shape [b,m,n]':<18}{'gradient':<10}{'path':<30}{'rel diff':>10}{'cosine':>10}{'sv min':>8}{'sv max':>8}{'sec':>7}")
    for shape, kind, name, d, cos, lo, hi, dt in rows:
        print(f"{str(list(shape)):<18}{kind:<10}{name:<30}{d:>10.4f}{cos:>10.5f}{lo:>8.3f}{hi:>8.3f}{dt:>7.2f}")


if __name__ == "__main__":
    main()
