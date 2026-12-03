"""6.5 Phan tich do nhay doi voi file/quan sat ngoai lai. KHONG loai file nao khoi phan tich chinh.
Moi kich ban chay lai LMM tren NHANH CHINH (strict_avg, specparam 1-40) voi dung dac trung chinh + cong suat tuyet doi, roi so voi baseline.
Tieu chi loai duoc dinh nghia KHACH QUAN tu log QC / du lieu (khong chon theo ket qua):
  S1_EC_EO     : file UNM co ti le alpha EC/EO < 1.0 o bat ky nhanh nao (nghi nhan EO/EC sai)   [log QC tien xu ly]
  S2_TECH      : file co < 20 epoch sau lam sach hoac bien do max > 300 uV o bat ky nhanh nao    [log QC tien xu ly]
  S3_S1_S2     : hop cua S1 va S2
  S4_STAT_OUT  : quan sat co |robust z (MAD)| > 3.5 trong nhom (rieng tung mo hinh)
  S5_LOSO      : bo lan luot tung nguoi (jackknife) -> khoang dao dong cua he so va p
Chay:  python stage6_sensitivity.py <duong_dan_multiverse_qc_live.csv cua UNM>
Dau ra: sensitivity_exclusions.csv, sensitivity_results.csv, sensitivity_comparison.csv, sensitivity_loso_summary.csv"""
import os, sys, numpy as np, pandas as pd
import stage6_lmm_sens as L  # ban sao co them tham so; stage6_lmm.py giu nguyen
from stage6_common import *

MIN_EPOCHS, MAX_UV, ECEO_MIN, Z_THR = 20, 300.0, 1.0, 3.5
PRIM = lambda fam, br, fr: br == PRIMARY_PREPRO and fr in ("NA", PRIMARY_FREQ)

def build_exclusions(qc_csv):
    q = pd.read_csv(qc_csv)
    q = q[q["dataset"] == "UNM"].copy()
    q["subject"] = q["file"].str.extract(r"(sub-\d+)")[0]; q["session"] = q["file"].str.extract(r"(ses-\d+)")[0]
    q = q[q["alpha_ec_over_eo"].notna() | q["n_epochs_after"].notna() | q["qc_max_abs_uV"].notna()]
    g = q.groupby(["subject", "session"]).agg(eceo_min=("alpha_ec_over_eo", "min"),
                                              n_ep_min=("n_epochs_after", "min"), amp_max=("qc_max_abs_uV", "max")).reset_index()
    g["S1_EC_EO"] = g["eceo_min"] < ECEO_MIN
    g["S2_TECH"] = (g["n_ep_min"] < MIN_EPOCHS) | (g["amp_max"] > MAX_UV)
    g["S3_S1_S2"] = g["S1_EC_EO"] | g["S2_TECH"]
    return g

def scen_sets(g):
    return {k: set(map(tuple, g.loc[g[k], ["subject", "session"]].values)) for k in ("S1_EC_EO", "S2_TECH", "S3_S1_S2")}

def _tag(r, scen, n_drop=0):
    r = r.copy(); r["scenario"] = scen; r["n_files_dropped"] = n_drop; return r

def main(qc_csv, out=OUT_DIR):
    os.makedirs(out, exist_ok=True)
    g = build_exclusions(qc_csv); g.to_csv(f"{out}/sensitivity_exclusions.csv", index=False)
    sets = scen_sets(g)
    for k, v in sets.items(): print(f"{k}: {len(v)} file ->", sorted(v))
    res = [_tag(L.run(False, "main", only=PRIM), "S0_BASELINE")]
    for k, v in sets.items():
        # chi ap dung cho UNM (log QC la cua UNM); UCSD giu nguyen de so sanh duoc
        r = L.run(False, "main", drop=v, only=PRIM)
        base_ucsd = res[0][res[0].dataset == "UCSD"]
        res.append(_tag(pd.concat([r[r.dataset == "UNM"], base_ucsd]), k, len(v)))
    res.append(_tag(L.run(False, "main", only=PRIM, outlier_z=Z_THR), "S4_STAT_OUT"))
    R = pd.concat(res, ignore_index=True); R.to_csv(f"{out}/sensitivity_results.csv", index=False)
    key = ["dataset", "contrast", "var"]
    b = R[R.scenario == "S0_BASELINE"][key + ["beta_z", "p", "q_bh"]].rename(columns={"beta_z": "beta0", "p": "p0", "q_bh": "q0"})
    C = R[R.scenario != "S0_BASELINE"].merge(b, on=key)
    C["d_beta"] = C.beta_z - C.beta0
    C["sign_flip"] = np.sign(C.beta_z) != np.sign(C.beta0)
    C["sig_change"] = (C.q_bh < .05) != (C.q0 < .05)
    C = C[key + ["scenario", "n_obs", "beta0", "beta_z", "d_beta", "p0", "p", "q0", "q_bh", "sign_flip", "sig_change"]]
    C.to_csv(f"{out}/sensitivity_comparison.csv", index=False)
    print("\nTHAY DOI KET LUAN (q<0.05) hoac DAO DAU:"); print(C[C.sig_change | C.sign_flip].round(4).to_string())
    # LOSO
    rows = []
    for ds in DATASETS:
        subs = sorted(prepare(ds, "band", PRIMARY_PREPRO, "NA", "alpha_rel")["subject"].unique())
        for s in subs:
            r = L.run(False, "loso", drop={s}, only=PRIM, datasets=[ds]); r["left_out"] = s; rows.append(r)
    LO = pd.concat(rows, ignore_index=True)
    S = LO.groupby(key).agg(beta_min=("beta_z", "min"), beta_max=("beta_z", "max"), p_max=("p", "max"), p_min=("p", "min"),
                            n_runs=("left_out", "nunique"), n_p_lt_05=("p", lambda x: int((x < .05).sum()))).reset_index()
    S = S.merge(b[key + ["beta0", "p0"]], on=key); S["sign_stable"] = (S.beta_min * S.beta_max) > 0
    S.to_csv(f"{out}/sensitivity_loso_summary.csv", index=False)
    print("\nLOSO (cac dac trung chinh):"); print(S[S["var"].isin(PRIMARY_VARS)].round(3).to_string())

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "multiverse_qc_live.csv")
