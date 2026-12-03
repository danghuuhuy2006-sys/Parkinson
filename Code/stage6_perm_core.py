"""Loi hoan vi (chi numpy) cho stage6_perm_lrt.py - tach rieng de kiem thu duoc khi khong co statsmodels."""
import numpy as np


def design(age=None, sex=None, n=None):
    """Thiet ke rut gon: hang so (+ tuoi) (+ gioi dummy). Tra ve ma tran (n, k)."""
    cols = [np.ones(n)]
    if age is not None:
        cols.append(np.asarray(age, float))
    if sex is not None:
        s = np.asarray(sex).astype(str)
        lv = sorted(set(s))
        for l in lv[1:]:
            cols.append((s == l).astype(float))
    return np.column_stack(cols)


def freedman_lane(y, g, X, B, rng):
    """Hoan vi Freedman-Lane cho he so nhom g (0/1) trong y ~ X + g, hai phia.
    Hoan vi phan du cua mo hinh rut gon (y ~ X); thong ke = t cua g. Tra ve (beta, t_obs, p)."""
    y = np.asarray(y, float); g = np.asarray(g, float); n = len(y)
    Xf = np.column_stack([X, g]); k = Xf.shape[1]
    XtXi_gg = np.linalg.inv(Xf.T @ Xf)[-1, -1]

    def stat(Y):
        coef = np.linalg.lstsq(Xf, Y, rcond=None)[0]
        res = Y - Xf @ coef
        s2 = (res ** 2).sum(axis=0) / (n - k)
        return coef[-1], coef[-1] / np.sqrt(s2 * XtXi_gg)

    beta, tobs = stat(y)
    cr = np.linalg.lstsq(X, y, rcond=None)[0]
    fit = X @ cr; e = y - fit
    idx = np.argsort(rng.random((B, n)), axis=1)
    _, t = stat(fit[:, None] + e[idx].T)
    p = (1 + np.sum(np.abs(t) >= abs(tobs) - 1e-12)) / (B + 1)
    return float(beta), float(tobs), float(p)


def sign_flip(d, B, rng):
    """Hoan vi doi dau cho hieu ung ghep cap (d = ON - OFF moi nguoi), hai phia, thong ke = t mot mau."""
    d = np.asarray(d, float); m = len(d)
    def t1(D):
        return D.mean(axis=-1) / (D.std(axis=-1, ddof=1) / np.sqrt(m))
    tobs = float(t1(d))
    S = rng.choice([-1.0, 1.0], size=(B, m))
    t = t1(S * d[None, :])
    p = (1 + np.sum(np.abs(t) >= abs(tobs) - 1e-12)) / (B + 1)
    return float(d.mean()), tobs, float(p)
