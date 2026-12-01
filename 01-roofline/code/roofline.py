"""
Roofline model: draw a roofline and place kernels on it.

    attainable GFLOP/s = min(peak GFLOP/s, bandwidth GB/s * operational intensity)

Usage:
    python roofline.py            # draws figures/a100-roofline.png from spec-sheet numbers
"""
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")


def attainable(oi, peak_gflops, bw_gbs):
    """Attainable performance (GFLOP/s) at operational intensity oi (FLOP/byte)."""
    return np.minimum(peak_gflops, bw_gbs * np.asarray(oi, dtype=float))


def ridge_point(peak_gflops, bw_gbs):
    """Smallest operational intensity that can reach peak compute."""
    return peak_gflops / bw_gbs


def plot_roofline(ax, bw_gbs, ceilings, points=(), xlim=(1 / 32, 1024)):
    """
    ceilings: list of (label, peak_gflops), highest first. Each becomes a flat roof.
    points:   list of (label, oi, gflops) measured or estimated kernels.
    """
    x = np.logspace(np.log2(xlim[0]), np.log2(xlim[1]), 400, base=2)
    for i, (label, peak) in enumerate(ceilings):
        style = "-" if i == 0 else "--"
        ax.plot(x, attainable(x, peak, bw_gbs), style, lw=2 if i == 0 else 1.3,
                label=f"{label}: {peak:,.0f} GFLOP/s, ridge {ridge_point(peak, bw_gbs):.1f} FLOP/B")
    for i, (label, oi, perf) in enumerate(points):
        ax.plot(oi, perf, "o", ms=7)
        ax.annotate(label, (oi, perf), textcoords="offset points",
                    xytext=(6, -12 if i % 2 == 0 else 8), fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=10)
    ax.set_xlim(*xlim)
    ax.set_xlabel("Operational intensity (FLOP per byte of DRAM traffic)")
    ax.set_ylabel("Attainable performance (GFLOP/s)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")


def a100_example():
    # NVIDIA A100 40GB spec-sheet numbers (dense, no sparsity). Verify against the datasheet you use.
    bw = 1555.0                     # GB/s HBM2
    ceilings = [
        ("FP16 tensor core", 312_000.0),
        ("TF32 tensor core", 156_000.0),
        ("FP32 CUDA cores", 19_500.0),
    ]
    # Estimated operational intensities (fp32/fp16, ideal caching). See kernels.py.
    points = [
        ("vector add (fp32)", 1 / 12, attainable(1 / 12, 19_500, bw)),
        ("softmax / layernorm (fp16), ~1", 1.0, attainable(1.0, 312_000, bw)),
        ("GEMM 4096 fp16", 4096 / 3, attainable(4096 / 3, 312_000, bw)),
    ]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    plot_roofline(ax, bw, ceilings, points, xlim=(1 / 32, 4096))
    ax.set_title("A100 40GB roofline (spec sheet, upper bounds)")
    fig.tight_layout()
    out = os.path.join(FIG, "a100-roofline.png")
    fig.savefig(out, dpi=150)
    print("wrote", os.path.normpath(out))


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    a100_example()
