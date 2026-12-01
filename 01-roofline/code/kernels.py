"""
Operational intensity (OI) of common kernels, counted by hand.

OI = floating-point operations / bytes moved to and from DRAM.
These assume perfect caching (each array element crosses DRAM once),
which is the *best case*. Real OI is lower when caches miss.

Run:  python kernels.py
"""

F32 = 4  # bytes per float32


def vector_add(n):
    """c[i] = a[i] + b[i]: 1 FLOP, read 2 floats, write 1 float."""
    return n * 1, n * 3 * F32


def saxpy(n):
    """y[i] = a*x[i] + y[i]: 2 FLOPs, read x and y, write y."""
    return n * 2, n * 3 * F32


def dot(n):
    """s += x[i]*y[i]: 2 FLOPs, read 2 floats."""
    return n * 2, n * 2 * F32


def gemm_naive_no_reuse(n):
    """C = A @ B where every multiply-add re-reads A and B from DRAM (no cache)."""
    return 2 * n**3, 2 * n**3 * F32  # each of the n^3 FMAs loads 2 floats


def gemm_ideal(n):
    """C = A @ B with perfect reuse: read A and B once, write C once."""
    return 2 * n**3, 3 * n * n * F32


def gemm_tiled(n, t):
    """
    Blocked GEMM with t x t tiles held on chip (shared memory / cache).
    For each of the (n/t)^2 output tiles we stream n/t pairs of A and B tiles.
    Bytes = 2 * n^3 / t floats read + n^2 written.  OI -> t/4 for large n.
    """
    reads = 2 * n**3 / t
    return 2 * n**3, (reads + n * n) * F32


def stencil_7pt(n):
    """3-D 7-point Jacobi: out = c0*u + c1*(6 neighbours). ~8 FLOPs per point,
    read u once and write out once if the cache holds a few planes."""
    pts = n**3
    return 8 * pts, 2 * pts * F32


def oi(flops_bytes):
    f, b = flops_bytes
    return f / b


if __name__ == "__main__":
    n = 4096
    rows = [
        ("vector add", oi(vector_add(n))),
        ("SAXPY", oi(saxpy(n))),
        ("dot product", oi(dot(n))),
        ("7-point stencil", oi(stencil_7pt(256))),
        ("GEMM, no reuse", oi(gemm_naive_no_reuse(n))),
        ("GEMM, 16x16 tiles", oi(gemm_tiled(n, 16))),
        ("GEMM, 64x64 tiles", oi(gemm_tiled(n, 64))),
        ("GEMM, ideal (n=4096)", oi(gemm_ideal(n))),
    ]
    print(f"{'kernel':24s} OI (FLOP/byte, fp32)")
    for name, v in rows:
        print(f"{name:24s} {v:8.3f}")
