# -*- coding: utf-8 -*-
"""
Giai đoạn 5.3: Thống kê trên cả 8 nhánh ĐA VŨ TRỤ + tổng hợp "specification
curve" đánh giá độ ổn định (robustness) của kết quả qua các lựa chọn tiền
xử lý/phân tích khác nhau.

Với mỗi trong 8 nhánh (epoch_mode x ref_mode x specparam_freq_range), chạy
lại đúng 3 so sánh đã thống nhất ở bản Giai đoạn 5 trước (nay là Giai đoạn
5.3, một bước con của đa vũ trụ):
  A. PD_ON vs PD_OFF   (Wilcoxon, paired, within-subject)
  B. PD_OFF vs Control (Mann-Whitney, independent) - so sánh chính
  C. PD_ON vs Control  (Mann-Whitney, independent) - phụ

Biến: 6 band power tương đối + specparam fixed-mode (exponent, offset,
alpha_peak_cf/pw/bw), lọc passed_quality=True, BH-FDR riêng theo từng họ
(dataset x comparison x var_group x BRANCH) -- vẫn tách theo từng nhánh
trước, vì mỗi nhánh là một "vũ trụ" phân tích độc lập, không trộn p-value
giữa các nhánh.

SAU ĐÓ tổng hợp specification curve: với mỗi (dataset, comparison, feature),
đếm trong 8 nhánh có bao nhiêu nhánh cho kết quả có ý nghĩa (q<0.05) và
hướng (dấu effect size) có nhất quán giữa các nhánh hay không. Một phát hiện
chỉ nên được xem là "ổn định" nếu có ý nghĩa ở phần lớn (quy ước: >=6/8,
tùy chỉnh ROBUST_MIN_BRANCHES bên dưới) nhánh VÀ cùng hướng ở toàn bộ 8
nhánh.

Input: 8 bộ band_power_global_*.csv + specparam_fixed_*.csv (từ
multiverse_features.py), đặt trong INPUT_DIR.
Output (OUTPUT_DIR):
  multiverse_results_long.csv      - mọi kiểm định, mọi nhánh
  multiverse_specification_curve.csv - tổng hợp theo feature, đếm nhánh có ý nghĩa + nhất quán hướng
  multiverse_robust_findings.csv   - chỉ các phát hiện ĐƯỢC XEM LÀ ỔN ĐỊNH
"""

import os
import glob
import numpy as np
import pandas as pd
from scipy import stats

# ==========================================
# CẤU HÌNH
# ==========================================
INPUT_DIR = r"C:\Users\PC\Documents\NCKH\Parkinson\Features_Multiverse"
OUTPUT_DIR = r"C:\Users\PC\Documents\NCKH\Parkinson\Multiverse_Outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

DATASETS = ["UNM", "UCSD"]
EPOCH_MODES = ["strict", "loose"]
REF_MODES = ["avg", "orig"]
FREQ_TAGS = ["1-40", "3-40"]

BAND_POWER_VARS = ["delta_rel", "theta_slow_rel", "theta_fast_rel",
                    "alpha_rel", "beta_low_rel", "beta_high_rel"]
SPECPARAM_VARS = ["exponent", "offset", "alpha_peak_cf", "alpha_peak_pw", "alpha_peak_bw"]

ALPHA_FDR = 0.05
ROBUST_MIN_BRANCHES = 6  # trên tổng 8 nhánh

COMPARISONS = [
    ("PD_ON_vs_PD_OFF", "paired", "PD_ON", "PD_OFF"),
    ("PD_OFF_vs_Control", "independent", "PD_OFF", "Control"),
    ("PD_ON_vs_Control", "independent", "PD_ON", "Control"),
]


def multipletests_fdr_bh(pvals, alpha=0.05):
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q_ranked = ranked * n / (np.arange(1, n + 1))
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0, 1)
    q = np.empty(n)
    q[order] = q_ranked
    return q < alpha, q


def cohens_dz(diff):
    diff = np.asarray(diff, dtype=float)
    diff = diff[~np.isnan(diff)]
    if len(diff) < 2 or np.std(diff, ddof=1) == 0:
        return np.nan
    return np.mean(diff) / np.std(diff, ddof=1)


def cohens_d_indep(x, y):
    x = np.asarray(x, dtype=float); x = x[~np.isnan(x)]
    y = np.asarray(y, dtype=float); y = y[~np.isnan(y)]
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return np.nan
    pooled_sd = np.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / (nx + ny - 2))
    return np.nan if pooled_sd == 0 else (np.mean(x) - np.mean(y)) / pooled_sd


def paired_test(df_wide, group_a_col, group_b_col):
    sub = df_wide[[group_a_col, group_b_col]].dropna()
    n = len(sub)
    if n < 3:
        return dict(n=n, p_raw=np.nan, effect=np.nan, mean_a=np.nan, mean_b=np.nan)
    diff = sub[group_a_col].values - sub[group_b_col].values
    try:
        _, p = stats.wilcoxon(sub[group_a_col], sub[group_b_col])
    except ValueError:
        p = np.nan
    return dict(n=n, p_raw=p, effect=cohens_dz(diff),
                mean_a=sub[group_a_col].mean(), mean_b=sub[group_b_col].mean())


def independent_test(series_a, series_b):
    a, b = series_a.dropna(), series_b.dropna()
    na, nb = len(a), len(b)
    if na < 3 or nb < 3:
        return dict(n_a=na, n_b=nb, p_raw=np.nan, effect=np.nan, mean_a=np.nan, mean_b=np.nan)
    try:
        _, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    except ValueError:
        p = np.nan
    return dict(n_a=na, n_b=nb, p_raw=p, effect=cohens_d_indep(a, b), mean_a=a.mean(), mean_b=b.mean())


def load_branch(dataset, epoch_mode, ref_mode, freq_tag):
    bp_path = os.path.join(INPUT_DIR, f"band_power_global_{dataset}_{epoch_mode}_{ref_mode}.csv")
    sp_path = os.path.join(INPUT_DIR, f"specparam_fixed_{dataset}_{epoch_mode}_{ref_mode}_{freq_tag}.csv")
    bp = pd.read_csv(bp_path)
    sp = pd.read_csv(sp_path)
    sp_ok = sp[sp["passed_quality"] == True].copy()
    return bp, sp_ok


def run_branch(dataset, epoch_mode, ref_mode, freq_tag):
    bp, sp_ok = load_branch(dataset, epoch_mode, ref_mode, freq_tag)
    results = []
    for var_group_name, df_src, var_list in [("band_power", bp, BAND_POWER_VARS),
                                               ("specparam", sp_ok, SPECPARAM_VARS)]:
        for comp_name, comp_kind, group_a, group_b in COMPARISONS:
            batch_rows = []
            for var in var_list:
                if comp_kind == "paired":
                    wide = df_src.pivot_table(index="subject", columns="group", values=var, aggfunc="first")
                    if group_a not in wide.columns or group_b not in wide.columns:
                        continue
                    r = paired_test(wide, group_a, group_b)
                    row = dict(feature=var, n_a=r["n"], n_b=r["n"], p_raw=r["p_raw"],
                               effect_size=r["effect"], mean_a=r["mean_a"], mean_b=r["mean_b"])
                else:
                    a = df_src.loc[df_src["group"] == group_a, var]
                    b = df_src.loc[df_src["group"] == group_b, var]
                    r = independent_test(a, b)
                    row = dict(feature=var, n_a=r["n_a"], n_b=r["n_b"], p_raw=r["p_raw"],
                               effect_size=r["effect"], mean_a=r["mean_a"], mean_b=r["mean_b"])
                row.update(dataset=dataset, var_group=var_group_name, comparison=comp_name,
                           epoch_mode=epoch_mode, ref_mode=ref_mode, specparam_freq_range=freq_tag)
                batch_rows.append(row)

            pvals = [r["p_raw"] for r in batch_rows]
            valid_idx = [i for i, p in enumerate(pvals) if not np.isnan(p)]
            q = np.full(len(pvals), np.nan)
            if valid_idx:
                _, q_valid = multipletests_fdr_bh([pvals[i] for i in valid_idx], ALPHA_FDR)
                for j, i in enumerate(valid_idx):
                    q[i] = q_valid[j]
            for row, qv in zip(batch_rows, q):
                row["p_fdr"] = qv
                row["significant_fdr"] = bool(qv < ALPHA_FDR) if not np.isnan(qv) else False
                results.append(row)
    return results


def branch_tag(epoch_mode, ref_mode, freq_tag):
    return f"{epoch_mode}_{ref_mode}_{freq_tag}"


if __name__ == "__main__":
    all_results = []
    for dataset in DATASETS:
        for epoch_mode in EPOCH_MODES:
            for ref_mode in REF_MODES:
                for freq_tag in FREQ_TAGS:
                    print(f"[{dataset}] nhánh {branch_tag(epoch_mode, ref_mode, freq_tag)} ...")
                    try:
                        all_results.extend(run_branch(dataset, epoch_mode, ref_mode, freq_tag))
                    except FileNotFoundError as e:
                        print(f"  Thiếu file đầu vào, bỏ qua nhánh này: {e}")
                        continue

    df = pd.DataFrame(all_results)
    df["branch"] = df.apply(lambda r: branch_tag(r["epoch_mode"], r["ref_mode"], r["specparam_freq_range"]), axis=1)
    df.to_csv(os.path.join(OUTPUT_DIR, "multiverse_results_long.csv"), index=False)

    # ---- Specification curve: tổng hợp theo (dataset, comparison, var_group, feature) ----
    spec_rows = []
    group_cols = ["dataset", "comparison", "var_group", "feature"]
    for key, g in df.groupby(group_cols):
        n_branches = len(g)
        n_sig = int(g["significant_fdr"].sum())
        signs = np.sign(g["effect_size"].dropna())
        direction_consistent = bool(len(signs) > 0 and (signs == signs.iloc[0]).all())
        majority_sign = int(signs.mode().iloc[0]) if len(signs) > 0 else 0
        robust = (n_sig >= ROBUST_MIN_BRANCHES) and direction_consistent
        row = dict(zip(group_cols, key))
        row.update(n_branches=n_branches, n_significant=n_sig,
                   direction_consistent=direction_consistent,
                   majority_sign=majority_sign, robust_finding=robust,
                   median_p_fdr=g["p_fdr"].median(), median_effect=g["effect_size"].median())
        spec_rows.append(row)
    df_spec = pd.DataFrame(spec_rows).sort_values(["dataset", "comparison", "n_significant"], ascending=[True, True, False])
    df_spec.to_csv(os.path.join(OUTPUT_DIR, "multiverse_specification_curve.csv"), index=False)

    df_robust = df_spec[df_spec["robust_finding"]].copy()
    df_robust.to_csv(os.path.join(OUTPUT_DIR, "multiverse_robust_findings.csv"), index=False)

    print("\n" + "=" * 70)
    print("TỔNG HỢP SPECIFICATION CURVE (ĐA VŨ TRỤ)")
    print("=" * 70)
    for dataset in DATASETS:
        print(f"\n--- {dataset} ---")
        sub = df_spec[df_spec.dataset == dataset]
        for _, row in sub.iterrows():
            flag = "ỔN ĐỊNH" if row.robust_finding else ""
            print(f"  [{row.comparison}] {row.feature} ({row.var_group}): "
                  f"{row.n_significant}/{row.n_branches} nhánh có ý nghĩa, "
                  f"hướng {'nhất quán' if row.direction_consistent else 'KHÔNG nhất quán'} "
                  f"{flag}")

    print(f"\nĐã lưu: {OUTPUT_DIR}")
    print(" - multiverse_results_long.csv          (mọi kiểm định, mọi nhánh)")
    print(" - multiverse_specification_curve.csv   (tổng hợp theo feature)")
    print(" - multiverse_robust_findings.csv       (chỉ phát hiện ổn định, "
          f">= {ROBUST_MIN_BRANCHES}/8 nhánh có ý nghĩa + hướng nhất quán)")
