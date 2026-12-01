"""
Measure a rough roofline for YOUR machine with NumPy, then place real kernels on it.

- Memory roof: a large streaming add (c = a + b), counted as 3 arrays moved.
- Compute roof: the fastest large float32 matrix multiply we can run.
- Points: vector add, dot product and matmul at several sizes.

These are "attainable with NumPy" numbers, not vendor peaks. NumPy's matmul
calls the system BLAS, which may use special units (on Apple silicon, the
matrix coprocessor), so the compute roof can be far above a single core.

Run:  python measure.py      (takes ~30 s, writes figures/my-machine.png)
"""
import os
import platform
import time

import numpy as np

from roofline import plot_roofline, FIG
import matplotlib.pyplot as plt

F32 = 4


def best_time(fn, repeat=7):
    fn()  # warm up
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return min(ts)


def stream_add(n):
    a = np.random.rand(n).astype(np.float32)
    b = np.random.rand(n).astype(np.float32)
    c = np.empty_like(a)
    t = best_time(lambda: np.add(a, b, out=c))
    flops, bytes_ = n, 3 * n * F32
    return flops / bytes_, flops / t / 1e9, bytes_ / t / 1e9


def dot(n):
    a = np.random.rand(n).astype(np.float32)
    b = np.random.rand(n).astype(np.float32)
    t = best_time(lambda: np.dot(a, b))
    flops, bytes_ = 2 * n, 2 * n * F32
    return flops / bytes_, flops / t / 1e9


def matmul(n):
    a = np.random.rand(n, n).astype(np.float32)
    b = np.random.rand(n, n).astype(np.float32)
    c = np.empty((n, n), dtype=np.float32)
    with np.errstate(all="ignore"):  # macOS Accelerate can raise spurious FP warnings
        t = best_time(lambda: np.matmul(a, b, out=c), repeat=5)
    flops, bytes_ = 2 * n**3, 3 * n * n * F32  # ideal-reuse DRAM traffic
    return flops / bytes_, flops / t / 1e9


def main():
    big = 64 * 1024 * 1024  # 64M floats = 256 MB per array, far bigger than any cache
    _, add_gflops, bw = stream_add(big)
    mm = {n: matmul(n) for n in (64, 256, 1024, 2048, 4096)}
    peak = max(g for _, g in mm.values())
    d_oi, d_gflops = dot(big)

    print(f"machine        : {platform.machine()} {platform.processor()}")
    print(f"memory roof    : {bw:7.1f} GB/s   (streaming add, 3 x 256 MB arrays)")
    print(f"compute roof   : {peak:7.1f} GFLOP/s (best float32 matmul)")
    print(f"ridge point    : {peak / bw:7.1f} FLOP/byte")
    print(f"vector add     : OI {1/12:.3f}  -> {add_gflops:7.2f} GFLOP/s")
    print(f"dot product    : OI {d_oi:.3f}  -> {d_gflops:7.2f} GFLOP/s")
    for n, (oi_, g) in mm.items():
        print(f"matmul n={n:<5d}: OI {oi_:7.1f}  -> {g:7.1f} GFLOP/s")

    pts = [("vector add", 1 / 12, add_gflops), ("dot", d_oi, d_gflops)]
    pts += [(f"matmul {n}", oi_, g) for n, (oi_, g) in mm.items()]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    plot_roofline(ax, bw, [("measured matmul peak", peak)], pts, xlim=(1 / 32, 1024))
    ax.set_title(f"Measured roofline: {platform.machine()} (NumPy, float32)")
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    out = os.path.join(FIG, "my-machine.png")
    fig.savefig(out, dpi=150)
    print("wrote", os.path.normpath(out))


if __name__ == "__main__":
    main()
