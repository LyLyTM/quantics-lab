"""Quantics tensor train (QTT) thu nhỏ, thư viện chuẩn thuần.

Tái dựng tường minh cơ chế trong abstract arXiv:2612.35517 (QuanticsKS):
orbital/Hamiltonian trên lưới 2^L điểm được reshape chỉ số theo bit
(quantics) rồi nén bằng TT-SVD. Chỉ đọc abstract, không đọc toàn văn;
mọi số liệu ở đây là của mô hình đồ chơi 1D/2D tự dựng, không phải
số liệu DFT thật của bài báo.

SVD một phía trái (U, sigma) tính bằng QR Householder + Jacobi một phía
trên R^T: tránh bình phương số điều kiện của cách Gram M M^T, vốn làm
hạng bị thổi phồng khi tol chặt hơn ~1e-8 tương đối.
"""
import math
import random


# ---------------------------------------------------------------- SVD nhỏ
def qr_r(A):
    """QR Householder cho A (c x r, c >= r); trả R (r x r) tam giác trên."""
    c = len(A)
    r = len(A[0])
    a = [row[:] for row in A]
    for k in range(r):
        norm = math.sqrt(sum(a[i][k] ** 2 for i in range(k, c)))
        if norm == 0.0:
            continue
        alpha = -math.copysign(norm, a[k][k]) if a[k][k] != 0.0 else -norm
        v = [0.0] * k + [a[k][k] - alpha] + [a[i][k] for i in range(k + 1, c)]
        # Chuẩn hoá v trước: cột cực nhỏ làm 2/||v||^2 tràn thành inf/nan.
        scale = max(abs(x) for x in v)
        if scale == 0.0:
            continue
        v = [x / scale for x in v]
        vv = sum(x * x for x in v)
        if vv == 0.0:
            continue
        beta = 2.0 / vv
        for j in range(k, r):
            dot = sum(v[i] * a[i][j] for i in range(k, c))
            f = beta * dot
            for i in range(k, c):
                a[i][j] -= f * v[i]
    return [row[:] for row in a[:r]]


def jacobi_svd_cols(B):
    """SVD bằng Jacobi một phía trực giao hoá cột: B = U diag(sig) V^T.

    Trả (U, sig, V) với sig giảm dần. Chính xác cho giá trị kỳ dị nhỏ
    hơn cách Gram vì không bình phương ma trận.
    """
    m = len(B)
    n = len(B[0])
    a = [row[:] for row in B]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(100):
        done = True
        for p in range(n):
            for q in range(p + 1, n):
                alpha = sum(a[i][p] ** 2 for i in range(m))
                beta = sum(a[i][q] ** 2 for i in range(m))
                gamma = sum(a[i][p] * a[i][q] for i in range(m))
                if alpha == 0.0 or beta == 0.0:
                    continue
                if abs(gamma) <= 1e-15 * math.sqrt(alpha * beta):
                    continue
                done = False
                zeta = (beta - alpha) / (2.0 * gamma)
                if zeta != 0.0:
                    t = math.copysign(1.0, zeta) / (abs(zeta) + math.sqrt(1.0 + zeta * zeta))
                else:
                    t = 1.0
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = c * t
                for i in range(m):
                    ap, aq = a[i][p], a[i][q]
                    a[i][p] = c * ap - s * aq
                    a[i][q] = s * ap + c * aq
                for i in range(n):
                    vp, vq = V[i][p], V[i][q]
                    V[i][p] = c * vp - s * vq
                    V[i][q] = s * vp + c * vq
        if done:
            break
    sig = [math.sqrt(sum(a[i][j] ** 2 for i in range(m))) for j in range(n)]
    U = [[a[i][j] / sig[j] if sig[j] > 0.0 else 0.0 for j in range(n)] for i in range(m)]
    idx = sorted(range(n), key=lambda j: -sig[j])
    sig = [sig[j] for j in idx]
    U = [[U[i][j] for j in idx] for i in range(m)]
    V = [[V[i][j] for j in idx] for i in range(n)]
    return U, sig, V


def svd_left(M):
    """(U, sig) của M (rows x cols), sig giảm dần, U trực chuẩn cột."""
    rows = len(M)
    cols = len(M[0])
    if rows <= cols:
        # M = R^T Q^T với QR của M^T; SVD của R^T cho U, sig của M.
        A = [[M[i][j] for i in range(rows)] for j in range(cols)]
        R = qr_r(A)
        B = [[R[j][i] for j in range(rows)] for i in range(rows)]
        U, sig, _ = jacobi_svd_cols(B)
        return U, sig
    U, sig, _ = jacobi_svd_cols(M)
    return U, sig


def jacobi_eig(A):
    """Trị riêng/vector riêng ma trận đối xứng nhỏ, trị riêng tăng dần."""
    n = len(A)
    a = [row[:] for row in A]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(80):
        off = sum(a[i][j] ** 2 for i in range(n) for j in range(n) if i != j)
        if off < 1e-28:
            break
        for p in range(n):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-300:
                    continue
                if a[p][p] != a[q][q]:
                    theta = 0.5 * math.atan2(2.0 * a[p][q], a[q][q] - a[p][p])
                else:
                    theta = math.pi / 4.0
                c, s = math.cos(theta), math.sin(theta)
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = c * akp - s * akq
                    a[k][q] = s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k] = c * apk - s * aqk
                    a[q][k] = s * apk + c * aqk
                for k in range(n):
                    vkp, vkq = V[k][p], V[k][q]
                    V[k][p] = c * vkp - s * vkq
                    V[k][q] = s * vkp + c * vkq
    vals = [a[i][i] for i in range(n)]
    idx = sorted(range(n), key=lambda i: vals[i])
    return [vals[i] for i in idx], [[V[r][i] for r in range(n)] for i in idx]


# ---------------------------------------------------------------- TT-SVD
def tt_svd(f, dims, max_rank=None, tol=0.0):
    """Nén vector f (len = prod(dims)) thành tensor train bằng TT-SVD.

    tol là sai số Frobenius tương đối đích: mỗi bond được ngân sách
    (tol*||f||)^2 / L cho đuôi giá trị kỳ dị bị cắt.
    Trả dict: cores (cores[k][i][s][a]), ranks, spectra, storage.
    """
    L = len(dims)
    total = 1
    for d in dims:
        total *= d
    if total != len(f):
        raise ValueError("prod(dims) != len(f)")
    norm = math.sqrt(sum(v * v for v in f))
    cores = []
    ranks = [1]
    spectra = []
    cur = list(f)
    rprev = 1
    for k in range(L - 1):
        rows = rprev * dims[k]
        cols = len(cur) // rows
        M = [cur[i * cols:(i + 1) * cols] for i in range(rows)]
        U, sig = svd_left(M)
        spectra.append(sig)
        r = len(sig)
        if tol > 0.0 and norm > 0.0:
            budget = (tol * norm) ** 2 / L
            tail = 0.0
            r = len(sig)
            for i in range(len(sig) - 1, -1, -1):
                if tail + sig[i] ** 2 <= budget:
                    tail += sig[i] ** 2
                    r = i
                else:
                    break
            r = max(r, 1)
        if max_rank is not None:
            r = min(r, max_rank)
        # Chặn ở hạng số: hướng sigma <= 1e-14 sigma0 là nhiễu thuần,
        # vector kỳ dị của chúng không còn trực chuẩn tin cậy được.
        if sig and sig[0] > 0.0:
            num_rank = sum(1 for v in sig if v > 1e-14 * sig[0])
            r = min(r, max(num_rank, 1))
        core = [[[U[i * dims[k] + s][a] for a in range(r)]
                 for s in range(dims[k])] for i in range(rprev)]
        cores.append(core)
        ranks.append(r)
        nxt = []
        for a in range(r):
            row = [0.0] * cols
            for i in range(rows):
                coef = U[i][a]
                if coef != 0.0:
                    Mi = M[i]
                    for t in range(cols):
                        row[t] += coef * Mi[t]
            nxt.extend(row)
        cur = nxt
        rprev = r
    cores.append([[[cur[i * dims[-1] + s]] for s in range(dims[-1])]
                  for i in range(rprev)])
    ranks.append(1)
    storage = sum(ranks[k] * dims[k] * ranks[k + 1] for k in range(L))
    return {"cores": cores, "ranks": ranks, "spectra": spectra,
            "storage": storage, "dims": list(dims)}


def reconstruct(tt):
    """Dựng lại vector đặc từ tensor train."""
    cur = [[1.0]]
    for core, d in zip(tt["cores"], tt["dims"]):
        rprev = len(core)
        rnext = len(core[0][0])
        new = []
        for vec in cur:
            for s in range(d):
                out = [0.0] * rnext
                for i in range(rprev):
                    if vec[i] != 0.0:
                        row = core[i][s]
                        vi = vec[i]
                        for a in range(rnext):
                            out[a] += vi * row[a]
                new.append(out)
        cur = new
    return [v[0] for v in cur]


def rel_error(f, g):
    num = math.sqrt(sum((a - b) ** 2 for a, b in zip(f, g)))
    den = math.sqrt(sum(a * a for a in f))
    return num / den if den > 0.0 else num


def infidelity(f, g):
    """1 - |<f,g>|^2 / (||f||^2 ||g||^2)."""
    dot = sum(a * b for a, b in zip(f, g))
    nf = sum(a * a for a in f)
    ng = sum(b * b for b in g)
    if nf == 0.0 or ng == 0.0:
        return 1.0
    return max(0.0, 1.0 - dot * dot / (nf * ng))


# ---------------------------------------------------------------- orbital 1D
def orbital(name, L):
    """Hàm orbital đồ chơi trên lưới x = i/2^L, i = 0..2^L-1."""
    N = 1 << L
    xs = [i / N for i in range(N)]
    if name == "gauss":
        return [math.exp(-((x - 0.5) / 0.08) ** 2) for x in xs]
    if name == "gauss_narrow":
        return [math.exp(-((x - 0.5) / 0.01) ** 2) for x in xs]
    if name == "cusp":
        return [math.exp(-abs(x - 0.5) / 0.05) for x in xs]
    if name == "cos8":
        return [math.cos(2.0 * math.pi * 8 * x) for x in xs]
    if name == "cos64":
        return [math.cos(2.0 * math.pi * 64 * x) for x in xs]
    if name == "step":
        return [1.0 if x >= 0.37 else 0.0 for x in xs]
    if name == "poly":
        return [x ** 3 - 2.0 * x + 1.0 for x in xs]
    if name == "inv":
        return [1.0 / (x + 0.01) for x in xs]
    if name == "chirp":
        return [math.sin(2.0 * math.pi * (4.0 * x + 40.0 * x * x)) for x in xs]
    if name == "hchain":
        centers = [0.1 + 0.08 * k for k in range(10)]
        return [sum(math.exp(-((x - c) / 0.03) ** 2) for c in centers) for x in xs]
    if name == "spike":
        f = [0.0] * N
        f[N // 3] = 1.0
        return f
    raise ValueError(name)


ORBITALS = ["gauss", "gauss_narrow", "cusp", "cos8", "cos64", "step",
            "poly", "inv", "chirp", "hchain", "spike"]


# ---------------------------------------------------------------- Hamiltonian
def hamiltonian_vector(L, potential):
    """Vector hoá ma trận H (N x N, N=2^L) theo bit xen kẽ (i_k, j_k).

    H = Laplacian ba đường chéo (2/h^2 trên chéo, -1/h^2 kề) + diag(V).
    potential: 'smooth' | 'cusp' | 'random'. Chỉ số vector là chữ số
    cơ số 4 (i_k*2 + j_k) từ bit cao xuống bit thấp, nên dims = [4]*L.
    """
    N = 1 << L
    h = 1.0 / N
    if potential == "smooth":
        V = [2.0 * math.cos(2.0 * math.pi * i / N) for i in range(N)]
    elif potential == "cusp":
        V = [-1.0 / (abs(i / N - 0.5) + 0.02) for i in range(N)]
    elif potential == "random":
        V = [random.Random(i).uniform(-1.0, 1.0) for i in range(N)]
    else:
        raise ValueError(potential)
    f = [0.0] * (4 ** L)
    for i in range(N):
        for j in (i - 1, i, i + 1):
            if j < 0 or j >= N:
                continue
            val = (2.0 / (h * h) + V[i]) if i == j else -1.0 / (h * h)
            idx = 0
            for k in range(L - 1, -1, -1):
                idx = idx * 4 + (((i >> k) & 1) * 2 + ((j >> k) & 1))
            f[idx] = val
    return f


# ---------------------------------------------------------------- orbital 2D
def orbital_2d(name, L, layout):
    """Orbital 2D trên lưới N x N; layout 'grouped' (bit x rồi bit y,
    dims=[2]*2L) hoặc 'interleaved' (xen kẽ theo thang, dims=[4]*L)."""
    N = 1 << L
    if name == "separable":
        fn = lambda x, y: math.exp(-((x - 0.5) / 0.1) ** 2 - ((y - 0.5) / 0.15) ** 2)
    elif name == "rotated":
        fn = lambda x, y: math.exp(-(((x - 0.5) + (y - 0.5)) / 0.07) ** 2
                                   - (((x - 0.5) - (y - 0.5)) / 0.3) ** 2)
    elif name == "ring":
        fn = lambda x, y: math.exp(-((math.hypot(x - 0.5, y - 0.5) - 0.25) / 0.03) ** 2)
    else:
        raise ValueError(name)
    grid = [[fn(i / N, j / N) for j in range(N)] for i in range(N)]
    if layout == "grouped":
        return [grid[i][j] for i in range(N) for j in range(N)], [2] * (2 * L)
    if layout == "interleaved":
        f = [0.0] * (4 ** L)
        for i in range(N):
            for j in range(N):
                idx = 0
                for k in range(L - 1, -1, -1):
                    idx = idx * 4 + (((i >> k) & 1) * 2 + ((j >> k) & 1))
                f[idx] = grid[i][j]
        return f, [4] * L
    raise ValueError(layout)


# ---------------------------------------------------------------- SCF đồ chơi
def _apply_h(psi, V, h):
    N = len(psi)
    out = [0.0] * N
    inv = 1.0 / (2.0 * h * h)
    for i in range(N):
        left = psi[i - 1] if i > 0 else 0.0
        right = psi[i + 1] if i < N - 1 else 0.0
        out[i] = (2.0 * psi[i] - left - right) * inv + V[i] * psi[i]
    return out


def solve_tridiag(a, b, c, d):
    """Giải hệ ba đường chéo Ax=d, pivot từng phần (a: dưới, b: chéo, c: trên)."""
    n = len(b)
    a, b, c, d = a[:], b[:], c[:], d[:]
    e = [0.0] * n
    for i in range(n - 1):
        if abs(b[i]) >= abs(a[i + 1]):
            if b[i] == 0.0:
                raise ZeroDivisionError("tridiag singular")
            f = a[i + 1] / b[i]
            b[i + 1] -= f * c[i]
            d[i + 1] -= f * d[i]
            a[i + 1] = 0.0
        else:
            f = b[i] / a[i + 1]
            b[i] = a[i + 1]
            tmp = b[i + 1]
            b[i + 1] = c[i] - f * tmp
            c[i] = tmp
            e[i] = c[i + 1] if i + 1 < n - 1 else 0.0
            d[i], d[i + 1] = d[i + 1], d[i] - f * d[i + 1]
            if i + 1 < n - 1:
                c[i + 1] = -f * e[i]
    x = [0.0] * n
    x[n - 1] = d[n - 1] / b[n - 1]
    if n > 1:
        x[n - 2] = (d[n - 2] - c[n - 2] * x[n - 1]) / b[n - 2]
    for i in range(n - 3, -1, -1):
        x[i] = (d[i] - c[i] * x[i + 1] - e[i] * x[i + 2]) / b[i]
    return x


def ground_state(V, h, iters=40):
    """Trạng thái cơ bản của H = -1/2 d2/dx2 + V.

    Lanczos thường hội tụ rất chậm vì bề rộng phổ ~2/h^2; dùng Lanczos
    shift-invert trên (H - sigma I)^-1 với sigma = min(V)-1 (dưới E0),
    mỗi bước một lần giải ba đường chéo O(N). Năng lượng lấy bằng
    thương Rayleigh của vector Ritz lớn nhất.
    """
    N = len(V)
    sigma = min(V) - 1.0
    inv = 1.0 / (2.0 * h * h)
    sub = [-inv] * N
    diag = [2.0 * inv + V[i] - sigma for i in range(N)]
    sup = [-inv] * N

    def apply_inv(psi):
        return solve_tridiag(sub, diag, sup, psi)

    q = [math.exp(-((i / N - 0.5) / 0.2) ** 2) for i in range(N)]
    nrm = math.sqrt(sum(x * x for x in q))
    q = [x / nrm for x in q]
    Q = [q]
    alpha = []
    beta = []
    w = apply_inv(q)
    a = sum(x * y for x, y in zip(q, w))
    alpha.append(a)
    w = [wi - a * qi for wi, qi in zip(w, q)]
    for k in range(1, iters):
        b = math.sqrt(sum(x * x for x in w))
        if b < 1e-13:
            break
        beta.append(b)
        q = [x / b for x in w]
        Q.append(q)
        w = apply_inv(q)
        a = sum(x * y for x, y in zip(q, w))
        alpha.append(a)
        w = [wi - a * qi - b * Q[k - 1][i] for i, (wi, qi) in enumerate(zip(w, q))]
        for qq in Q:
            d = sum(x * y for x, y in zip(qq, w))
            w = [wi - d * qi for wi, qi in zip(w, qq)]
    m = len(alpha)
    T = [[0.0] * m for _ in range(m)]
    for i in range(m):
        T[i][i] = alpha[i]
        if i < m - 1:
            T[i][i + 1] = T[i + 1][i] = beta[i]
    vals, vecs = jacobi_eig(T)  # tăng dần; Ritz lớn nhất = cuối
    psi = [sum(vecs[-1][k] * Q[k][i] for k in range(m)) for i in range(N)]
    nrm = math.sqrt(sum(x * x for x in psi))
    psi = [x / nrm for x in psi]
    return rayleigh(psi, V, h), psi


def hartree_potential(psi, h, U=6.0, lam=0.05):
    """V_H(i) = U * sum_j exp(-|x_i-x_j|/lam) rho_j h, rho = psi^2/h.

    Nhân mũ chập trong O(N) bằng hai lượt quét truy hồi.
    """
    N = len(psi)
    rho = [p * p / h for p in psi]
    decay = math.exp(-h / lam)
    left = [0.0] * N
    acc = 0.0
    for i in range(N):
        acc = rho[i] + decay * acc
        left[i] = acc
    right = [0.0] * N
    acc = 0.0
    for i in range(N - 1, -1, -1):
        acc = rho[i] + decay * acc
        right[i] = acc
    return [U * (left[i] + right[i] - rho[i]) * h for i in range(N)]


def scf(L=8, U=6.0, max_iter=40, tol=1e-10):
    """Vòng tự nhất quán đồ chơi: giếng đôi + Hartree, trộn 1/2.

    Trả (E, psi, V, history) với history = [(vòng, E, max|dV|)].
    """
    N = 1 << L
    h = 1.0 / N
    Vext = [-8.0 * math.exp(-((i / N - 0.35) / 0.06) ** 2)
            - 8.0 * math.exp(-((i / N - 0.65) / 0.06) ** 2) for i in range(N)]
    V = Vext[:]
    history = []
    E = psi = None
    for it in range(max_iter):
        E, psi = ground_state(V, h)
        VH = hartree_potential(psi, h, U=U)
        Vnew = [Vext[i] + VH[i] for i in range(N)]
        diff = max(abs(a - b) for a, b in zip(Vnew, V))
        history.append((it, E, diff))
        V = [0.5 * a + 0.5 * b for a, b in zip(V, Vnew)]
        if diff < tol:
            break
    E, psi = ground_state(V, h)
    return E, psi, V, history


def rayleigh(psi, V, h):
    Hp = _apply_h(psi, V, h)
    return sum(a * b for a, b in zip(psi, Hp)) / sum(a * a for a in psi)
