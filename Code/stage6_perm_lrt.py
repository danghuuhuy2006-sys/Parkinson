# -*- coding: utf-8 -*-
"""Stage 6 - kiem tra Wald z cua LMM bang (1) hoan vi va (2) kiem dinh ti so hop ly (LRT, ML).

  python stage6_perm_lrt.py            # 10000 hoan vi, dac trung chinh (6 rel + exponent + offset), nhanh chinh strict_avg
  python stage6_perm_lrt.py 5000 --abs # them cong suat tuyet doi (tham do), 5000 hoan vi
Moi truong: FEAT_DIR, S6_OUT, PERM_SEED (mac dinh 2026), cung participants nhu stage6_lmm.py.

(1) HOAN VI - phan tich dong hanh khong tham so cua cac doi chieu LMM, trong CUNG du lieu:
    PD_OFF vs Control, PD_ON vs Control : moi nguoi 1 gia tri (OFF hoac ON), OLS y ~ tuoi + gioi + nhom,
        Freedman-Lane (hoan vi phan du mo hinh rut gon) o muc NGUOI -> trao doi duoc chinh xac.
    PD_ON vs PD_OFF : hieu ON-OFF moi nguoi, hoan vi doi dau (khong can hiep bien vi tuoi/gioi triet tieu).
    Day KHONG phai chinh la mo hinh LMM (LMM dung ca 2 phien + hieu ung ngau nhien); no kiem tra cung gia thuyet
    ma khong can gia dinh chuan/Wald. He so (beta_perm) cua OLS co the lech nhe so voi beta LMM.
(2) LRT: fit ML (khong phai REML) mo hinh day du va mo hinh rut gon rang buoc dung doi chieu do
    (gop hai nhom lai), chi2 df=1. Doi chieu ON-OFF: gop PD_ON va PD_OFF.
Dau ra: perm_lrt_results.csv (p va q BH trong tung dataset x doi chieu x ho dac trung)."""
import os, sys, warnings
import numpy as np, pandas as pd
from scipy import stats
from stage6_common import *
from stage6_lmm import fit_one, contrast_rows
from stage6_perm_core import design, freedman_lane, sign_flip

warnings.filterwarnings("ignore")
args = [a for a in sys.argv[1:] if not a.startswith("--")]
NPERM = int(args[0]) if args else 10000
WITH_ABS = "--abs" in sys.argv
SEED = int(os.environ.get("PERM_SEED", "2026"))
os.makedirs(OUT_DIR, exist_ok=True)


def perm_rows(d, covars, rng):
    """-> dict contrast -> (beta_perm, t_perm, p_perm, n)"""
    out = {}
    subj = d.groupby(["subject", "group"], as_index=False).agg(y=("y", "mean"), age=("age", "first"), sex=("sex", "first"))
    for cn in ("PD_OFF_vs_Control", "PD_ON_vs_Control"):
        a = CONTRASTS[cn][0]
        s = subj[subj.group.isin([a, "Control"])].reset_index(drop=True)
        if s.group.nunique() < 2 or len(s) < 6:
            continue
        X = design(age=s.age if "age" in covars else None, sex=s.sex if "C(sex)" in covars else None, n=len(s))
        out[cn] = freedman_lane(s.y.values, (s.group == a).astype(float).values, X, NPERM, rng) + (len(s),)
    w = subj[subj.group.isin(["PD_ON", "PD_OFF"])].pivot(index="subject", columns="group", values="y").dropna()
    if len(w) >= 6:
        out["PD_ON_vs_PD_OFF"] = sign_flip((w["PD_ON"] - w["PD_OFF"]).values, NPERM, rng) + (len(w),)
    return out


def lrt_rows(d, covars):
    """-> dict contrast -> (chi2, p) ; NaN neu mo hinh khong fit duoc bang MixedLM."""
    nan = {cn: (np.nan, np.nan) for cn in CONTRASTS}
    full = fit_one(d, covars, reml=False)
    if not getattr(full, "_fit_method", "").startswith("mixedlm"):
        return nan
    out = {}
    for cn, (a, b) in CONTRASTS.items():
        d2 = d.copy()
        d2["group"] = d2["group"].replace({a: "Control"}) if b == "Control" else d2["group"].replace({a: "PD", b: "PD"})
        try:
            red = fit_one(d2, covars, reml=False)
            if not getattr(red, "_fit_method", "").startswith("mixedlm"):
                out[cn] = (np.nan, np.nan); continue
            chi2 = max(2 * (float(full.llf) - float(red.llf)), 0.0)
            out[cn] = (chi2, float(stats.chi2.sf(chi2, 1)))
        except Exception:
            out[cn] = (np.nan, np.nan)
    return out


def main():
    rng = np.random.default_rng(SEED)
    jobs = [("band", PRIMARY_PREPRO, "NA", v, "rel") for v in BAND_VARS]
    jobs += [("spec", PRIMARY_PREPRO, PRIMARY_FREQ, v, "spec") for v in ("exponent", "offset")]
    if WITH_ABS:
        jobs += [("band", PRIMARY_PREPRO, "NA", v, "abs") for v in ABS_VARS]
    rows = []
    for ds in DATASETS:
        for fam, br, fr, var, scale in jobs:
            try:
                d = prepare(ds, fam, br, fr, var)
            except FileNotFoundError:
                continue
            covars = []
            if d["age"].notna().all() and d["age"].nunique() > 1: covars.append("age")
            if d["sex"].notna().all() and d["sex"].nunique() > 1: covars.append("C(sex)")
            try:
                wald = fit_one(d, covars)
            except Exception as e:
                print(f"[LOI] {ds} {var}: {str(e)[:80]}"); continue
            pr, lr = perm_rows(d, covars, rng), lrt_rows(d, covars)
            for cn, (a, b) in CONTRASTS.items():
                est, se, p = contrast_rows(wald, d, a, b)
                bp, tp, pp, npm = pr.get(cn, (np.nan, np.nan, np.nan, 0))
                chi2, pl = lr[cn]
                rows.append(dict(dataset=ds, scale=scale, var=var, contrast=cn, n_obs=len(d), n_subj=d.subject.nunique(),
                                 beta_lmm=est, se_lmm=se, p_wald=p, chi2_lrt=chi2, p_lrt=pl,
                                 beta_perm=bp, t_perm=tp, p_perm=pp, n_perm_units=npm, nperm=NPERM,
                                 fit_method=getattr(wald, "_fit_method", "?")))
    r = pd.DataFrame(rows)
    g = ["dataset", "contrast", "scale"]
    for c in ("p_wald", "p_lrt", "p_perm"):
        r["q" + c[1:]] = np.nan
        ok = r[c].notna()
        r.loc[ok, "q" + c[1:]] = r[ok].groupby(g)[c].transform(lambda s: bh(s.values))
    r.to_csv(f"{OUT_DIR}/perm_lrt_results.csv", index=False)
    cols = ["dataset", "var", "contrast", "beta_lmm", "p_wald", "p_lrt", "p_perm", "q_wald", "q_lrt", "q_perm"]
    show = r[(r[["q_wald", "q_lrt", "q_perm"]] < 0.1).any(axis=1)]
    print(show[cols].round(4).to_string(index=False))
    dec = {k: (r["q_" + k] < 0.05) for k in ("wald", "lrt", "perm")}
    print("\nSo dong q<0.05 :", {k: int(v.sum()) for k, v in dec.items()}, "/", len(r))
    for k in ("lrt", "perm"):
        diff = r[dec["wald"] != dec[k]]
        print(f"Doi quyet dinh Wald -> {k}: {len(diff)} dong")
        if len(diff): print(diff[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
