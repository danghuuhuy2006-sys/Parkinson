"""Xuat du lieu da chuan bi cua mo hinh chinh (strict_avg, 1-40) de R (lme4) fit lai tren CHINH XAI cung so lieu."""
import os, pandas as pd
from stage6_common import *
os.makedirs(OUT_DIR, exist_ok=True)
rows = []
for ds in DATASETS:
    for fam, var_list in (("band", BAND_VARS), ("spec", ["exponent", "offset"])):
        for var in var_list:
            d = prepare(ds, fam, PRIMARY_PREPRO, "NA" if fam == "band" else PRIMARY_FREQ, var)
            d.insert(0, "dataset", ds); d.insert(1, "var", var); rows.append(d)
pd.concat(rows).to_csv(f"{OUT_DIR}/primary_model_data.csv", index=False)
print("saved", f"{OUT_DIR}/primary_model_data.csv")
