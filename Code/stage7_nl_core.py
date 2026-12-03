"""Stage 7 - loi tinh dac trung phi tuyen + ket noi chuc nang (thuan numpy/scipy, khong can MNE).
Dau vao: mang epochs (n_ep, n_ch, n_t), sfreq. Tat ca tra ve gia tri TRUNG BINH qua epoch va kenh (toan cuc)."""
import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert

BANDS_CONN = {"theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0)}
NL_FEATURES = ["hjorth_mobility", "hjorth_complexity", "perm_entropy", "spec_entropy", "higuchi_fd", "lz_complexity"]
CONN_FEATURES = [f"{m}_{b}" for m in ("pli", "wpli") for b in BANDS_CONN]

def _flat(x):                                   # (n_ep, n_ch, n_t) -> (n_series, n_t), tru trung binh tung chuoi
    s = x.reshape(-1, x.shape[-1]).astype(float)
    return s - s.mean(axis=1, keepdims=True)

def hjorth(x):
    s = _flat(x); d1 = np.diff(s, axis=1); d2 = np.diff(d1, axis=1)
    v0, v1, v2 = s.var(1), d1.var(1), d2.var(1)
    mob = np.sqrt(v1 / v0); comp = np.sqrt(v2 / v1) / mob
    return float(np.nanmean(mob)), float(np.nanmean(comp))

def perm_entropy(x, order=3):
    """Entropy hoan vi (bac 3, tre 1), chuan hoa [0,1] bang log(3!)."""
    s = _flat(x); a, b, c = s[:, :-2], s[:, 1:-1], s[:, 2:]
    code = 4 * (a < b) + 2 * (b < c) + (a < c)          # 8 ma, 6 mau hop le
    n = code.shape[1]; pe = []
    cnt = np.stack([(code == k).sum(1) for k in range(8)], 1) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.nansum(np.where(cnt > 0, cnt * np.log(cnt), 0), 1)
    return float(np.mean(h / np.log(6)))

def spectral_entropy(x, sfreq, fmin=1.0, fmax=30.0):
    s = _flat(x); n = s.shape[1]
    P = np.abs(np.fft.rfft(s * np.hanning(n), axis=1)) ** 2
    f = np.fft.rfftfreq(n, 1.0 / sfreq); m = (f >= fmin) & (f <= fmax)
    P = P[:, m]; P = P / P.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.nansum(np.where(P > 0, P * np.log(P), 0), 1) / np.log(P.shape[1])
    return float(np.mean(h))

def higuchi_fd(x, kmax=8):
    s = _flat(x); N = s.shape[1]; ks = np.arange(1, kmax + 1); L = []
    for k in ks:
        Lk = []
        for m in range(k):
            idx = np.arange(m, N, k); nn = len(idx) - 1
            if nn < 1: continue
            d = np.abs(np.diff(s[:, idx], axis=1)).sum(1)
            Lk.append(d * (N - 1) / (nn * k) / k)
        L.append(np.mean(Lk, axis=0))
    L = np.log(np.stack(L, 1)); X = np.log(1.0 / ks)
    X = X - X.mean(); slope = (L - L.mean(1, keepdims=True)) @ X / (X @ X)
    return float(np.mean(slope))                     # ~1 (tin hieu tron) ... ~2 (nhieu trang)

def _lz76(bits):
    """Do phuc tap Lempel-Ziv (Kaspar-Schuster) cua chuoi nhi phan list/ndarray."""
    n = len(bits); i, k, l = 0, 1, 1; k_max = 1; c = 1
    while True:
        if bits[i + k - 1] == bits[l + k - 1]:
            k += 1
            if l + k > n:
                c += 1; break
        else:
            k_max = max(k, k_max); i += 1
            if i == l:
                c += 1; l += k_max
                if l + 1 > n: break
                i, k, k_max = 0, 1, 1
            else:
                k = 1
    return c

def lz_complexity(x):
    """LZ76 nhi phan hoa theo trung vi, chuan hoa c*log2(n)/n (~1 voi chuoi ngau nhien)."""
    s = _flat(x); n = s.shape[1]; vals = []
    for row in s:
        b = (row > np.median(row)).astype(np.int8).tolist()
        vals.append(_lz76(b) * np.log2(n) / n)
    return float(np.mean(vals))

def connectivity(x, sfreq, bands=BANDS_CONN, trim=0.1):
    """PLI va wPLI toan cuc (trung binh nua tam giac tren) theo dai tan. Loc butter bac 4 zero-phase + Hilbert,
    cat 10% hai dau moi epoch de tranh hieu ung bien."""
    n_ep, n_ch, n_t = x.shape; iu = np.triu_indices(n_ch, 1); out = {}
    t0, t1 = int(trim * n_t), n_t - int(trim * n_t)
    for name, (lo, hi) in bands.items():
        sos = butter(4, [lo, hi], btype="bandpass", fs=sfreq, output="sos")
        pli_e, wpli_e = [], []
        for e in range(n_ep):
            z = hilbert(sosfiltfilt(sos, x[e] - x[e].mean(1, keepdims=True), axis=1), axis=1)[:, t0:t1]
            re, im = z.real, z.imag
            cross = im[:, None, :] * re[None, :, :] - re[:, None, :] * im[None, :, :]     # Im(z_i conj z_j)
            cross = cross[iu[0], iu[1], :]
            pli_e.append(np.abs(np.mean(np.sign(cross), axis=1)).mean())
            num = np.abs(cross.mean(1)); den = np.abs(cross).mean(1)
            wpli_e.append(np.nanmean(np.where(den > 0, num / den, np.nan)))
        out[f"pli_{name}"] = float(np.mean(pli_e)); out[f"wpli_{name}"] = float(np.mean(wpli_e))
    return out

def all_features(x, sfreq, do_lz=True, do_conn=True):
    mob, comp = hjorth(x)
    r = dict(hjorth_mobility=mob, hjorth_complexity=comp, perm_entropy=perm_entropy(x),
             spec_entropy=spectral_entropy(x, sfreq), higuchi_fd=higuchi_fd(x))
    r["lz_complexity"] = lz_complexity(x) if do_lz else np.nan
    if do_conn: r.update(connectivity(x, sfreq))
    return r
