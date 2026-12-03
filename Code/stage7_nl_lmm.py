"""Stage 7.2 - LMM cho dac trung phi tuyen/ket noi (HO DAC TRUNG THAM DO MOI, FDR RIENG).
Dat file nay CUNG THU MUC voi stage6_common.py / stage6_lmm.py (dung lai fit_one, contrast_rows, bh).
Mo hinh: y_z ~ group + age + sex + (1|subject); 3 doi chieu; BH-FDR trong dataset x contrast x family x nhanh.
Families: 'nonlinear' (6 dac trung) va 'connectivity' (6 dac trung) - moi family 1 lan FDR rieng.
Chay: python stage7_nl_lmm.py     Moi truong: NL_DIR (mac dinh Features_NL), S7_OUT (mac dinh Stage7_Outputs)"""
import stage7_paths  # noqa: dat duong dan mac dinh truoc khi doc os.environ
import os, glob, warnings, numpy as np, pandas as pd
from stage6_common import load_covariates, logit, bh, CONTRASTS, DATASETS
from stage6_lmm import fit_one, contrast_rows
from stage7_nl_core import NL_FEATURES, CONN_FEATURES
warnings.filterwarnings("ignore")
PREPRO_ROOT = os.environ.get("PREPRO_ROOT", r"C:\Users\PC\Downloads\Parkinson")
NL_DIR = os.environ.get("NL_DIR", os.path.join(PREPRO_ROOT, "Features_NL")); OUT = os.environ.get("S7_OUT", "Stage7_Outputs"); os.makedirs(OUT, exist_ok=True)
PRIMARY_BRANCH = "strict_avg"; ROBUST_MIN = 0.75
LOGIT_VARS = {"perm_entropy", "spec_entropy"} | set(CONN_FEATURES)     # gioi han (0,1)
FAMILY = {**{v: "nonlinear" for v in NL_FEATURES}, **{v: "connectivity" for v in CONN_FEATURES}}

def run():
    found = glob.glob(os.path.join(NL_DIR, "nl_features_*.csv"))
    print(f"NL_DIR = {NL_DIR}: {len(found)} file nl_features_*.csv")
    if not found: raise SystemExit("Khong thay nl_features_*.csv -> dat $env:NL_DIR dung thu muc (hoac PREPRO_ROOT)")
    rows = []
    for ds in DATASETS:
        cov = load_covariates(ds)
        for fp in sorted(glob.glob(os.path.join(NL_DIR, f"nl_features_{ds}_*.csv"))):
            e, r = os.path.basename(fp).replace(".csv", "").split("_")[-2:]; br = f"{e}_{r}"
            if os.path.getsize(fp) < 10:
                print(f'  BO QUA file rong: {fp} (xoa di hoac chay lai stage7_nl_extract.py {br})'); continue
            df = pd.read_csv(fp)
            if df.empty: print(f'  BO QUA file khong co dong: {fp}'); continue
            for var in FAMILY:
                if var not in df or df[var].isna().all(): continue
                x = df[var].astype(float); y = logit(x) if var in LOGIT_VARS else x
                d = df[["subject", "session", "group"]].copy(); d["y_raw"] = y.replace([np.inf, -np.inf], np.nan).values
                d = d.merge(cov, on="subject", how="left").dropna(subset=["y_raw"])
                d["y"] = (d.y_raw - d.y_raw.mean()) / d.y_raw.std(ddof=1)
                covars = []
                if d.age.notna().all() and d.age.nunique() > 1: covars.append("age")
                if d.sex.notna().all() and d.sex.nunique() > 1: covars.append("C(sex)")
                try: res = fit_one(d, covars)
                except Exception as ex:
                    rows.append(dict(dataset=ds, branch=br, var=var, error=str(ex)[:80])); continue
                for cn, (a, b) in CONTRASTS.items():
                    est, se, p = contrast_rows(res, d, a, b)
                    rows.append(dict(dataset=ds, branch=br, var=var, family=FAMILY[var], contrast=cn, beta_z=est, se=se,
                        ci_lo=est - 1.96 * se, ci_hi=est + 1.96 * se, p=p, n_obs=len(d), n_subj=d.subject.nunique(),
                        covars="+".join(covars) or "none", fit_method=getattr(res, "_fit_method", "?"),
                        primary=(br == PRIMARY_BRANCH), exploratory=True))
    r = pd.DataFrame(rows)
    if "p" not in r.columns:
        raise SystemExit("Moi mo hinh deu loi: " + (r["error"].dropna().iloc[0] if "error" in r else "khong co dong nao"))
    ok = r["p"].notna()
    r.loc[ok, "q_bh"] = r[ok].groupby(["dataset", "contrast", "family", "branch"])["p"].transform(lambda s: bh(s.values))
    r["sig"] = r["q_bh"] < 0.05
    return r

def robustness(r):
    r = r[r.p.notna()]
    out = r.groupby(["dataset", "contrast", "family", "var"]).apply(lambda s: pd.Series(dict(
        n_branches=len(s), n_sig=int(s.sig.sum()), frac_sig=s.sig.mean(), sign_consistent=bool(np.sign(s.beta_z).nunique() == 1),
        primary_beta=s.loc[s.primary, "beta_z"].mean(), primary_q=s.loc[s.primary, "q_bh"].mean()))).reset_index()
    out["robust"] = (out.frac_sig >= ROBUST_MIN) & out.sign_consistent
    return out

if __name__ == "__main__":
    r = run(); r.to_csv(f"{OUT}/nl_lmm_all_branches.csv", index=False)
    rb = robustness(r); rb.to_csv(f"{OUT}/nl_lmm_robustness.csv", index=False)
    r[r.primary.fillna(False).astype(bool)].to_csv(f"{OUT}/nl_lmm_PRIMARY_strict_avg.csv", index=False)
    print(r[r.primary.fillna(False).astype(bool)][["dataset","contrast","var","beta_z","ci_lo","ci_hi","p","q_bh"]].round(4).to_string())
    print("\nBen vung:"); print(rb[rb.robust].to_string() if rb.robust.any() else "(khong dac trung nao ben vung)")
