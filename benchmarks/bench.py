"""Benchmark quantics-lab: 8 bảng. Chạy: python3 -m benchmarks.bench"""
import math
import random
import time

from quantics.core import (ORBITALS, hamiltonian_vector, infidelity, orbital,
                           orbital_2d, rayleigh, reconstruct, rel_error, scf,
                           tt_svd)


def table1_rank_vs_L():
    print("== 1. Hạng/lưu trữ theo L (tol=1e-10): hạng bão hoà, nén tăng hàm mũ ==")
    print(f"{'orbital':14s} " + " ".join(f"L={L}: hạng/lưu/nén" for L in (10, 12, 14)))
    for name in ORBITALS:
        cells = []
        for L in (10, 12, 14):
            f = orbital(name, L)
            tt = tt_svd(f, [2] * L, tol=1e-10)
            cells.append(f"{max(tt['ranks']):3d}/{tt['storage']:5d}/{len(f)/tt['storage']:7.1f}x")
        print(f"{name:14s} " + "  ".join(cells))


def table2_tol_sweep():
    print("\n== 2. Quét tol (L=14): hạng tăng logarit, sai số thật << tol ==")
    for name in ("gauss", "gauss_narrow", "inv", "chirp", "hchain", "cusp"):
        f = orbital(name, 14)
        cells = []
        for tol in (1e-6, 1e-10, 1e-13):
            tt = tt_svd(f, [2] * 14, tol=tol)
            err = rel_error(f, reconstruct(tt))
            cells.append(f"tol={tol:g}: hạng {max(tt['ranks']):2d}, err {err:.1e}")
        print(f"{name:14s} " + " | ".join(cells))


def table3_spectra():
    print("\n== 3. Phổ giá trị kỳ dị bond giữa (L=12): họ hạng đúng vs đuôi dài ==")
    for name in ("cusp", "step", "cos64", "poly", "gauss", "chirp"):
        f = orbital(name, 12)
        tt = tt_svd(f, [2] * 12)  # không cắt: phổ đầy đủ
        sig = tt["spectra"][5]
        top = ", ".join(f"{s / sig[0]:.1e}" for s in sig[:8])
        print(f"{name:14s} sigma/sigma0 bond 6: {top}")


def table4_hamiltonian():
    print("\n== 4. Hamiltonian quantics xen kẽ (dims=[4]*L, tol=1e-10) ==")
    for potential in ("smooth", "cusp", "random"):
        cells = []
        for L in (6, 8, 10):
            if potential == "random" and L == 10:
                cells.append("L=10: bỏ (vector 4^10, hạng phình)")
                continue
            f = hamiltonian_vector(L, potential)
            tt = tt_svd(f, [4] * L, tol=1e-10)
            N = 1 << L
            cells.append(f"L={L} N={N}: hạng {max(tt['ranks'])}, lưu {tt['storage']}, "
                         f"nén so đặc {N*N/tt['storage']:.0f}x")
        print(f"V {potential:8s} " + " | ".join(cells))


def table5_2d():
    print("\n== 5. Orbital 2D L=6: grouped (bit x|bit y) vs interleaved (xen thang) ==")
    for name in ("separable", "rotated", "ring"):
        fg, dg = orbital_2d(name, 6, "grouped")
        fi, di = orbital_2d(name, 6, "interleaved")
        tg = tt_svd(fg, dg, tol=1e-10)
        ti = tt_svd(fi, di, tol=1e-10)
        print(f"{name:12s} grouped hạng {max(tg['ranks']):3d} lưu {tg['storage']:6d} | "
              f"interleaved hạng {max(ti['ranks']):3d} lưu {ti['storage']:6d} | đặc {len(fg)}")


def table6_noise():
    print("\n== 6. Sàn nhiễu (gauss L=12 + nhiễu Gauss eps): tol dưới sàn nhiễu phá nén ==")
    rng = random.Random(1)
    base = orbital("gauss", 12)
    for eps in (0.0, 1e-8, 1e-6, 1e-4):
        f = [b + eps * rng.gauss(0, 1) for b in base]
        cells = []
        for tol in (1e-6, 1e-10):
            tt = tt_svd(f, [2] * 12, tol=tol)
            cells.append(f"tol={tol:g}: hạng {max(tt['ranks'])}, lưu {tt['storage']}")
        print(f"eps={eps:g}  " + " | ".join(cells) + f"  (đặc {len(base)})")


def table7_ops():
    print("\n== 7. Phép toán và số tâm (L=12, tol=1e-10) ==")
    L, N = 12, 1 << 12
    a = [math.exp(-((i / N - 0.3) / 0.05) ** 2) for i in range(N)]
    b = [math.exp(-((i / N - 0.7) / 0.05) ** 2) for i in range(N)]
    for nm, f in [("a", a), ("a+b", [x + y for x, y in zip(a, b)]),
                  ("a*b", [x * y for x, y in zip(a, b)]),
                  ("a^2", [x * x for x in a]), ("sqrt(a)", [math.sqrt(x) for x in a])]:
        tt = tt_svd(f, [2] * L, tol=1e-10)
        print(f"  {nm:8s} hạng {max(tt['ranks']):3d} lưu {tt['storage']}")
    for nc in (1, 2, 4, 8, 16, 32):
        centers = [(k + 0.5) / nc for k in range(nc)]
        f = [sum(math.exp(-((i / N - c) / (0.4 / nc)) ** 2) for c in centers)
             for i in range(N)]
        tt = tt_svd(f, [2] * L, tol=1e-10)
        print(f"  {nc:2d} tâm (bề rộng co theo khoảng cách) hạng {max(tt['ranks']):3d} lưu {tt['storage']}")


def table8_scf():
    print("\n== 8. SCF đồ chơi giếng đôi + Hartree (L=8, N=256) và nén orbital ==")
    L, N = 8, 1 << 8
    h = 1.0 / N
    t0 = time.time()
    E, psi, V, history = scf(L=L)
    print(f"  SCF hội tụ {len(history)} vòng, E={E:.10f}, "
          f"max|dV| cuối {history[-1][2]:.1e}, {time.time()-t0:.1f}s")
    print(f"  {'chi':>4s} {'lưu':>6s} {'infidelity':>12s} {'dE':>12s} {'dE/infid':>12s}")
    for chi in (1, 2, 3, 4, 5, 6, 8, 10):
        tt = tt_svd(psi, [2] * L, max_rank=chi)
        g = reconstruct(tt)
        infid = infidelity(psi, g)
        dE = rayleigh(g, V, h) - E
        ratio = dE / infid if infid > 0 else float("nan")
        print(f"  {chi:4d} {tt['storage']:6d} {infid:12.3e} {dE:12.3e} {ratio:12.3e}")


if __name__ == "__main__":
    t0 = time.time()
    table1_rank_vs_L()
    table2_tol_sweep()
    table3_spectra()
    table4_hamiltonian()
    table5_2d()
    table6_noise()
    table7_ops()
    table8_scf()
    print(f"\nTổng thời gian benchmark: {time.time()-t0:.1f}s")
