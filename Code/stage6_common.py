"""Stage 6 - dung chung: nap du lieu, covariate, dinh nghia nhanh, bien doi.
PRIMARY = strict_avg + specparam 1-40 Hz (fixed mode), chot truoc khi xem ket qua.
7 nhanh con lai chay song song voi cung code (robustness)."""
import os, re, numpy as np, pandas as pd

FEAT_DIR = os.environ.get("FEAT_DIR", r"C:\Users\PC\Downloads\Parkinson\Multiverse_features")
OUT_DIR  = os.environ.get("S6_OUT", r"C:\Users\PC\Downloads\Parkinson\Stage6_Outputs")
_HERE = os.path.dirname(os.path.abspath(__file__))
# Mac dinh tim participants_UNM.tsv / participants_UCSD.tsv NGAY CANH script; co the ghi de bang bien moi truong
UNM_PART  = UNM_PARTICIPANTS  = os.environ.get("UNM_PARTICIPANTS", r"C:\Users\PC\Downloads\Parkinson\Data\UNM dataset\participants.tsv")
UCSD_PART = UCSD_PARTICIPANTS = os.environ.get("UCSD_PARTICIPANTS", r"C:\Users\PC\Downloads\Parkinson\Data\UCSD dataset\participants.tsv")
ALLOW_NO_COV = os.environ.get("ALLOW_NO_COVARIATES", "0") == "1"
DATASETS = ["UNM", "UCSD"]
EPOCHS, REFS, FREQS = ["strict", "loose"], ["avg", "orig"], ["1-40", "3-40"]
PRIMARY_PREPRO, PRIMARY_FREQ = "strict_avg", "1-40"

BAND_VARS = [f"{b}_rel" for b in ["delta","theta_slow","theta_fast","alpha","beta_low","beta_high"]]
ABS_VARS = [f"{b}_abs" for b in ["delta","theta_slow","theta_fast","alpha","beta_low","beta_high"]] + ["total_power_1_30Hz"]
SPEC_VARS = ["exponent", "offset", "alpha_peak_cf", "alpha_peak_pw"]
# Dac trung chinh (pre-specified, khong chon theo ket qua): 6 band rel + exponent + offset
PRIMARY_VARS = BAND_VARS + ["exponent", "offset"]
CONTRASTS = {"PD_OFF_vs_Control": ("PD_OFF", "Control"),
             "PD_ON_vs_Control":  ("PD_ON",  "Control"),
             "PD_ON_vs_PD_OFF":   ("PD_ON",  "PD_OFF")}

def branches():
    """list (family, branch_label, freq) - band power 4 nhanh, specparam 8 nhanh."""
    out = []
    for e in EPOCHS:
        for r in REFS:
            out.append(("band", f"{e}_{r}", "NA"))
    for e in EPOCHS:
        for r in REFS:
            for f in FREQS:
                out.append(("spec", f"{e}_{r}", f))
    return out

def is_primary(branch, freq):
    return branch == PRIMARY_PREPRO and freq in ("NA", PRIMARY_FREQ)

def load_branch(ds, family, branch, freq):
    e, r = branch.split("_")
    fn = (f"band_power_global_{ds}_{e}_{r}.csv" if family == "band"
          else f"specparam_fixed_{ds}_{e}_{r}_{freq}.csv")
    df = pd.read_csv(os.path.join(FEAT_DIR, fn))
    if family == "spec":
        df = df[df["passed_quality"].astype(str).str.lower() == "true"].copy()
    return df

def logit(p, eps=1e-6):
    p = np.clip(p.astype(float), eps, 1 - eps)
    return np.log(p / (1 - p))

def transform(df, var):
    """relative power -> logit; hf ratio -> logit; con lai giu nguyen."""
    x = df[var].astype(float)
    if var.endswith("_abs") or var == "total_power_1_30Hz":
        return np.log(x.where(x > 0))                       # cong suat tuyet doi -> log
    return logit(x) if (var.endswith("_rel") or var == "hf_to_total_ratio") else x

def load_covariates(ds):
    """Tra ve DataFrame subject, age, sex (nan neu khong co file). Tu dong nhan cot sex/gender."""
    path = UNM_PART if ds == "UNM" else UCSD_PART
    if not path or not os.path.exists(path):
        if ALLOW_NO_COV:
            return pd.DataFrame(columns=["subject", "age", "sex"])
        raise FileNotFoundError(f"Khong tim thay participants cho {ds}: '{path}'. Dat file canh script hoac bien moi truong "
                                f"({'UNM' if ds=='UNM' else 'UCSD'}_PARTICIPANTS). De chay KHONG covariate: ALLOW_NO_COVARIATES=1")
    p = pd.read_csv(path, sep=None, engine="python")
    p.columns = [c.strip().lower() for c in p.columns]
    idc = next(c for c in p.columns if c in ("participant_id", "subject", "id"))
    sc = next((c for c in p.columns if c in ("sex", "gender")), None)
    out = pd.DataFrame({"subject": p[idc].astype(str),
                        "age": pd.to_numeric(p.get("age"), errors="coerce"),
                        "sex": p[sc].astype(str).str.lower().str[0] if sc else np.nan})
    return out.drop_duplicates("subject")

def prepare(ds, family, branch, freq, var, add_hf=False):
    """Bang long (1 dong / subject-session) da bien doi + z-score + covariate."""
    df = load_branch(ds, family, branch, freq)
    cov = load_covariates(ds)
    d = df[["subject", "session", "group"]].copy()
    y = transform(df, var).replace([np.inf, -np.inf], np.nan)
    d["y_raw"] = y.values
    if add_hf:
        # specparam CSV khong co hf -> lay tu file band power cung nhanh tien xu ly (cung subject/session)
        if "hf_to_total_ratio" in df:
            d["hf"] = transform(df, "hf_to_total_ratio").values
        else:
            bp = load_branch(ds, "band", branch, "NA")[["subject", "session", "hf_to_total_ratio"]]
            bp["hf"] = transform(bp, "hf_to_total_ratio").values
            d = d.merge(bp[["subject", "session", "hf"]], on=["subject", "session"], how="left")
    d = d.merge(cov, on="subject", how="left").dropna(subset=["y_raw"])
    sd = d["y_raw"].std(ddof=1)
    d["y"] = (d["y_raw"] - d["y_raw"].mean()) / sd          # z-score -> he so ~ d chuan hoa
    return d

def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.empty(n); prev = 1.0
    for i in range(n - 1, -1, -1):
        prev = min(prev, p[o[i]] * n / (i + 1)); q[o[i]] = prev
    return q
