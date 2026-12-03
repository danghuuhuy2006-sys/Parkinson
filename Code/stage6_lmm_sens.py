"""6.1 LMM (statsmodels MixedLM): y_z ~ group + age + sex [+ hf] + (1 | subject)
Moi dataset 1 mo hinh/dac trung/nhanh; Control la reference. 3 doi chieu qua Wald t-test tuyen tinh.
Chay:  python stage6_lmm.py
Moi truong: FEAT_DIR, UNM_PARTICIPANTS, UCSD_PARTICIPANTS, S6_OUT"""
import os, warnings, numpy as np, pandas as pd
import statsmodels.formula.api as smf
from stage6_common import *

warnings.filterwarnings("ignore")
os.makedirs(OUT_DIR, exist_ok=True)

def fit_one(d, covars, reml=True):
    """MixedLM REML. Neu 'Singular matrix' (phuong sai random ~0 / nhieu subject chi 1 quan sat) thi thu lan luot
    cac bo toi uu khac; cuoi cung OLS voi SE gom cum theo subject (ghi ro trong cot fit_method)."""
    f = "y ~ C(group, Treatment('Control'))" + "".join(f" + {c}" for c in covars)
    last = None
    for name, meth in (("mixedlm_lbfgs_powell", ["lbfgs", "powell"]), ("mixedlm_powell", ["powell"]),
                       ("mixedlm_nm", ["nm"]), ("mixedlm_bfgs", ["bfgs"])):
        try:
            res = smf.mixedlm(f, d, groups=d["subject"]).fit(reml=reml, method=meth)
            _ = res.cov_params()                      # kiem tra ma tran hiep phuong sai dung duoc
            if not np.isfinite(np.asarray(res.bse_fe)).all(): raise ValueError("SE khong huu han")
            res._fit_method = name; return res
        except Exception as e:
            last = e
    ols = smf.ols(f, d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["subject"])[0]})
    ols._fit_method = "ols_cluster_robust(fallback)"
    return ols

def contrast_rows(res, d, a, b):
    names = list(res.fe_params.index)
    def col(g):
        k = f"C(group, Treatment('Control'))[T.{g}]"
        return names.index(k) if k in names else None
    L = np.zeros(len(names))
    if col(a) is not None: L[col(a)] += 1
    if b != "Control": L[col(b)] -= 1
    if not hasattr(res, "fe_params"):                 # ket qua OLS: dung params
        res.fe_params = res.params
    t = res.t_test(L.reshape(1, -1), use_t=False)   # Wald z
    est, se, p = float(t.effect[0]), float(t.sd[0][0]), float(t.pvalue)
    return est, se, p

def _robust_z(x):
    med = np.median(x); mad = np.median(np.abs(x - med)) * 1.4826
    return (x - med) / mad if mad > 0 else np.zeros_like(x)

def run(add_hf=False, tag="main", drop=None, only=None, outlier_z=None, datasets=None):
    """drop: tap hop cac (subject, session) hoac 'subject' (bo ca nguoi). only: ham (fam, br, fr)->bool de gioi han nhanh.
    outlier_z: neu dat (vd 3.5) thi bo quan sat co |robust z| > nguong cua y trong tung nhom, rieng tung mo hinh."""
    rows = []
    for ds in (datasets or DATASETS):
        for fam, br, fr in branches():
            if only is not None and not only(fam, br, fr):
                continue
            vars_ = (BAND_VARS + ABS_VARS) if fam == "band" else ["exponent", "offset"]
            for var in vars_:
                try:
                    d = prepare(ds, fam, br, fr, var, add_hf=add_hf)
                except FileNotFoundError:
                    continue
                if drop:
                    pairs = {x for x in drop if isinstance(x, tuple)}; subs = {x for x in drop if isinstance(x, str)}
                    d = d[~(d.apply(lambda r: (r.subject, r.session) in pairs, axis=1) | d["subject"].isin(subs))]
                if outlier_z is not None:
                    z = d.groupby("group")["y"].transform(lambda s: pd.Series(_robust_z(s.values), index=s.index))
                    d = d[z.abs() <= outlier_z]
                covars = []
                if d["age"].notna().all() and d["age"].nunique() > 1: covars.append("age")
                if d["sex"].notna().all() and d["sex"].nunique() > 1: covars.append("C(sex)")
                if add_hf and d["hf"].notna().all(): covars.append("hf")
                try:
                    res = fit_one(d, covars)
                except Exception as e:
                    rows.append(dict(dataset=ds, family=fam, branch=br, freq=fr, var=var, error=str(e)[:80])); continue
                for cn, (a, b) in CONTRASTS.items():
                    est, se, p = contrast_rows(res, d, a, b)
                    rows.append(dict(dataset=ds, family=fam, branch=br, freq=fr, var=var, scale=("abs" if (var in ABS_VARS) else "rel" if fam == "band" else "spec"), contrast=cn,
                        beta_z=est, se=se, ci_lo=est-1.96*se, ci_hi=est+1.96*se, p=p,
                        n_obs=len(d), n_subj=d.subject.nunique(), covars="+".join(covars) or "none",
                        fit_method=getattr(res, "_fit_method", "?"),
                        converged=bool(getattr(res, "converged", True)),
                        var_subject=(float(res.cov_re.iloc[0, 0]) if hasattr(res, "cov_re") else np.nan),
                        primary=is_primary(br, fr) and var in PRIMARY_VARS, model=tag))
    r = pd.DataFrame(rows)
    if "primary" in r.columns:
        r["primary"] = r["primary"].fillna(False).astype(bool)   # dong loi khong co co 'primary'
    if "p" not in r.columns:
        print("--- TOAN BO CAC LUOT FIT MO HINH BI LOI ---")
        if "error" in r.columns:
            print(r[["dataset", "var", "error"]].drop_duplicates().to_string())
        raise ValueError("Khong the sinh ra cot 'p': tat ca cac mo hinh LMM deu gap loi!")
    if "error" in r.columns and r["error"].notna().any():
        print(f"[CANH BAO] {int(r['error'].notna().sum())} mo hinh khong fit duoc (xem cot 'error'):")
        print(r[r["error"].notna()][["dataset", "branch", "freq", "var", "error"]].to_string())
    ok = r["p"].notna()
    r.loc[ok, "q_bh"] = r[ok].groupby(["dataset", "contrast", "family", "scale", "branch", "freq"])["p"].transform(lambda s: bh(s.values))
    r["sig"] = r["q_bh"] < 0.05
    return r

def robustness(r):
    """Ty le nhanh co q<0.05 va cung dau hieu ung (band: 4 nhanh doc lap, spec: 8)."""
    r = r[r["p"].notna()]                      # bo cac dong mo hinh bi loi
    g = r.groupby(["dataset", "contrast", "var", "family"])
    out = g.apply(lambda s: pd.Series(dict(
        n_branches=len(s), n_sig=int(s.sig.sum()),
        frac_sig=s.sig.mean(),
        sign_consistent=(np.sign(s.beta_z).nunique() == 1),
        primary_beta=s.loc[s.primary, "beta_z"].mean(), primary_q=s.loc[s.primary, "q_bh"].mean()))).reset_index()
    out["robust"] = (out.frac_sig >= ROBUST_MIN) & out.sign_consistent
    return out
ROBUST_MIN = 0.75

if __name__ == "__main__":
    main = run(False, "main");            main.to_csv(f"{OUT_DIR}/lmm_main_all_branches.csv", index=False)
    hf   = run(True, "hf_adjusted");      hf.to_csv(f"{OUT_DIR}/lmm_hf_sensitivity.csv", index=False)
    robustness(main).to_csv(f"{OUT_DIR}/lmm_robustness.csv", index=False)
    prim = main[main.primary.fillna(False).astype(bool)]
    prim.to_csv(f"{OUT_DIR}/lmm_PRIMARY_strict_avg_1-40.csv", index=False)
    print(prim[["dataset","contrast","var","beta_z","ci_lo","ci_hi","p","q_bh","covars","converged"]].round(4).to_string())
