"""Stage 7.3 - Phan loai ON/OFF cap ca nhan, kiem dinh cheo leave-one-subject-out (LOSO) + hoan vi nhan TRONG tung nguoi.
Thiet ke theo cap: voi moi nguoi i, u_i = (x_ON - x_OFF)/2. Mau huan luyen: (u_i, +1) & (-u_i, -1) => hoi quy ridge KHONG chan.
Cac epoch cua mot nguoi da duoc gop thanh 1 vector dac trung nen KHONG the roi vao ca train lan test (khong ro ri muc epoch).
Chon lambda bang LOSO long ben trong tap train (nested). Chuan hoa dac trung chi dung thong ke tap train.
Hoan vi: dao nhan ON/OFF ngau nhien tung nguoi (=dao dau u_i) -> lap lai TOAN BO quy trinh (ke ca chon lambda).
Bao cao: accuracy theo cap (+Clopper-Pearson), AUC gop (+bootstrap theo nguoi), p hoan vi. Cac bo dac trung chay song song; bo 'all' la bo chinh khai bao truoc.
Chay: python stage7_classify.py [--nperm 1000] [--branch strict_avg]      Moi truong: FEAT_DIR, NL_DIR, S7_OUT
Che do kiem chung: --cross (huan luyen UNM -> kiem UCSD va nguoc lai, chi dac trung toan cuc), --label order (nhan = thu tu phien: kiem tra troi/drift)."""
import stage7_paths  # noqa: dat duong dan mac dinh truoc khi doc os.environ
import os, re, sys, argparse, numpy as np, pandas as pd
from scipy.stats import beta as _beta

LAMS = np.array([0.03, 0.3, 3.0, 30.0])

def clopper(k, n, a=0.05):
    lo = _beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = _beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)

def _scale(U): return np.sqrt((U ** 2).mean(0)) + 1e-12

def _best_lambda(U, s):
    """LOSO ben trong (dong kin qua batch solve). Tra chi so lambda tot nhat (do chinh xac, hoa -> lambda lon)."""
    n, p = U.shape; O = U[:, :, None] * U[:, None, :]; A0 = O.sum(0); b0 = (s[:, None] * U).sum(0)
    best, bk = -1, 0
    for k, lam in enumerate(LAMS):
        A = A0[None] - O + (lam * n / 2) * np.eye(p)[None]; b = b0[None] - s[:, None] * U
        w = np.linalg.solve(A, b[:, :, None])[:, :, 0]; m = s * (w * U).sum(1)
        sc = (m > 0).mean() + 1e-6 * np.tanh(m).mean()
        if sc >= best: best, bk = sc, k
    return bk

def _fit(U, s, lam):
    n, p = U.shape
    return np.linalg.solve(U.T @ U + (lam * n / 2) * np.eye(p), U.T @ s)

def loso_scores(U, s):
    """Diem ngoai-fold pos_i = s_i * (w . u_i) cho tung nguoi (>0 = doan dung chieu nhan)."""
    n = len(s); pos = np.empty(n)
    for i in range(n):
        tr = np.arange(n) != i; sc = _scale(U[tr]); Ut = U[tr] / sc
        lam = LAMS[_best_lambda(Ut, s[tr])]; w = _fit(Ut, s[tr], lam)
        pos[i] = s[i] * ((U[i] / sc) @ w)
    return pos

def cross_scores(UA, sA, UB, sB):
    scA, scB = _scale(UA), _scale(UB); Ua = UA / scA
    w = _fit(Ua, sA, LAMS[_best_lambda(Ua, sA)])
    return sB * ((UB / scB) @ w)

def auc_pooled(pos):
    P, N = pos[:, None], -pos[None, :]
    return float(((P > N).mean() + 0.5 * (P == N).mean()))

def summarize(pos, rng, nboot=2000):
    n = len(pos); acc = float((pos > 0).mean()); lo, hi = clopper(int((pos > 0).sum()), n)
    bs = [auc_pooled(pos[rng.integers(0, n, n)]) for _ in range(nboot)]
    return dict(n_pairs=n, acc=acc, acc_lo=lo, acc_hi=hi, auc=auc_pooled(pos), auc_lo=float(np.percentile(bs, 2.5)), auc_hi=float(np.percentile(bs, 97.5)))

def perm_p(U, obs_stat, nperm, rng, fn):
    """fn(U, s) -> pos. Hoan vi: s ngau nhien +-1 moi nguoi. Thong ke = auc_pooled (cung thong ke voi quan sat)."""
    null = np.array([auc_pooled(fn(U, rng.choice([-1.0, 1.0], size=len(U)))) for _ in range(nperm)])
    return float((1 + (null >= obs_stat).sum()) / (1 + nperm)), null

def pairs_table(df, feats, label="med"):
    """df: 1 dong/ban ghi (subject, session, group + feats). Tra (U, subjects, order_flag) chi cho PD co du ON va OFF."""
    d = df[df.group.isin(["PD_ON", "PD_OFF"])].copy(); out = []
    for sub, g in d.groupby("subject"):
        on, off = g[g.group == "PD_ON"], g[g.group == "PD_OFF"]
        if len(on) != 1 or len(off) != 1: continue
        xon, xoff = on[feats].values[0].astype(float), off[feats].values[0].astype(float)
        if not (np.isfinite(xon).all() and np.isfinite(xoff).all()): continue
        n_on = re.findall(r"\d+", str(on.session.values[0])); n_off = re.findall(r"\d+", str(off.session.values[0]))
        on_first = (int(n_on[-1]) < int(n_off[-1])) if (n_on and n_off and n_on != n_off) else np.nan
        out.append((sub, xon, xoff, on_first))
    if not out: return np.empty((0, len(feats))), [], np.array([])
    subs = [o[0] for o in out]; X_on = np.array([o[1] for o in out]); X_off = np.array([o[2] for o in out]); of = np.array([o[3] for o in out], float)
    if label == "order":                                    # u = (muon - som)/2 ; s = +1
        sign = np.where(of == 1, -1.0, 1.0)[:, None]; U = (X_on - X_off) / 2 * sign
        return U[~np.isnan(of)], [s for s, k in zip(subs, of) if not np.isnan(k)], of[~np.isnan(of)]
    return (X_on - X_off) / 2, subs, of

def run_set(U, nperm, rng):
    pos = loso_scores(U, np.ones(len(U))); r = summarize(pos, rng)
    r["p_perm"], null = perm_p(U, r["auc"], nperm, rng, loso_scores); r["null_auc_mean"] = float(null.mean()); r["null_auc_95"] = float(np.percentile(null, 95))
    return r

# ---------------- chay thuc te ----------------
def load_feature_frame(ds, branch, set_name):
    from stage6_common import load_branch, logit, BAND_VARS
    from stage7_nl_core import NL_FEATURES, CONN_FEATURES
    NLD = os.environ.get("NL_DIR", os.path.join(os.environ.get("PREPRO_ROOT", r"C:\Users\PC\Downloads\Parkinson"), "Features_NL")); e, r = branch.split("_")
    bp = load_branch(ds, "band", branch, "NA")[["subject", "session", "group"] + BAND_VARS].copy()
    for v in BAND_VARS: bp[v] = logit(bp[v])
    nl = pd.read_csv(os.path.join(NLD, f"nl_features_{ds}_{e}_{r}.csv"))
    nlv = [c for c in NL_FEATURES + CONN_FEATURES if c in nl]
    for v in nlv:
        if v.startswith(("pli_", "wpli_")) or v in ("perm_entropy", "spec_entropy"): nl[v] = logit(nl[v])
    sets = {"band": (bp, BAND_VARS), "nl": (nl, [v for v in NL_FEATURES if v in nl]), "conn": (nl, [v for v in CONN_FEATURES if v in nl])}
    m = bp.merge(nl[["subject", "session"] + nlv], on=["subject", "session"], how="inner")
    sets["all"] = (m, BAND_VARS + nlv)
    return sets[set_name]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--nperm", type=int, default=1000); ap.add_argument("--branch", default="strict_avg")
    ap.add_argument("--label", default="med", choices=["med", "order"]); ap.add_argument("--cross", action="store_true"); ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(); rng = np.random.default_rng(a.seed); OUT = os.environ.get("S7_OUT", "Stage7_Outputs"); os.makedirs(OUT, exist_ok=True)
    rows = []
    for set_name in ("all", "band", "nl", "conn"):
        if a.cross:
            if set_name == "band": pass
            data = {}
            for ds in ("UNM", "UCSD"):
                df, feats = load_feature_frame(ds, a.branch, set_name); data[ds] = pairs_table(df, feats, a.label)[0]
            for src, dst in (("UNM", "UCSD"), ("UCSD", "UNM")):
                UA, UB = data[src], data[dst]; sA = np.ones(len(UA))
                pos = cross_scores(UA, sA, UB, np.ones(len(UB))); r = summarize(pos, rng)
                null = np.array([auc_pooled(cross_scores(UA, rng.choice([-1., 1.], len(UA)), UB, rng.choice([-1., 1.], len(UB)))) for _ in range(a.nperm)])
                r.update(p_perm=float((1 + (null >= r["auc"]).sum()) / (1 + a.nperm)), null_auc_mean=float(null.mean()), null_auc_95=float(np.percentile(null, 95)))
                rows.append(dict(mode="cross", train=src, test=dst, feature_set=set_name, label=a.label, branch=a.branch, primary_set=(set_name == "all"), **r)); print(rows[-1])
        else:
            for ds in ("UNM", "UCSD"):
                df, feats = load_feature_frame(ds, a.branch, set_name); U, subs, of = pairs_table(df, feats, a.label)
                if len(U) < 8: print(f"[{ds} {set_name}] chi {len(U)} cap -> bo qua"); continue
                r = run_set(U, a.nperm, rng); rows.append(dict(mode="within", dataset=ds, feature_set=set_name, n_features=len(feats), label=a.label, branch=a.branch, primary_set=(set_name == "all"), **r)); print(rows[-1])
    res = pd.DataFrame(rows)
    if len(res) and not a.cross:
        from stage6_common import bh
        res["q_bh_over_sets"] = res.groupby("dataset")["p_perm"].transform(lambda s: bh(s.values))
    res.to_csv(os.path.join(OUT, f"classify_{'cross' if a.cross else 'within'}_{a.label}_{a.branch}.csv"), index=False)
    print(res.round(3).to_string())
