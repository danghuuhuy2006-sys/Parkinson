# -*- coding: utf-8 -*-
"""Stage 6 - do nhay voi uoc luong PSD: Welch-mean (goc) vs Welch-median vs Multitaper-mean vs Multitaper-median.

KHONG sua multiverse_features.py. Script nay import no, thay duy nhat ham compute_welch_psd, roi chay lai
trich xuat dac trung (band power + specparam) voi CUNG tham so khac (BAND_DEFS, specparam, QC).
Moi bien the ghi vao thu muc rieng, DUNG CUNG ten file -> chay nguyen ven stage6_lmm.py bang FEAT_DIR:

  python stage6_psd_variants.py                  # 4 bien the x 4 nhanh tien xu ly x 2 dataset
  python stage6_psd_variants.py welch_median mt_median   # chi mot so bien the
  set FEAT_DIR=...\\Features_PSD_welch_median & set S6_OUT=...\\S6_welch_median & python stage6_lmm.py

Bien the:
  welch_mean   : tai lap dung ban goc (dung de kiem tra: phai khop band_power_global goc)
  welch_median : Welch moi epoch, trung vi qua epoch (thay cho trung binh)
  mt_mean      : multitaper moi epoch, trung binh qua epoch
  mt_median    : multitaper moi epoch, trung vi qua epoch
Sau do lay trung binh qua kenh (nhu ban goc).

Luu y: trung vi cua phan phoi chi-binh (PSD tung epoch) lech mot hang so nhan (~0.69 voi DOF=2) so voi trung binh.
Hang so nay nhu nhau cho moi file/kenh/tan so nen: triet tieu o cong suat tuong doi, chi doi offset va log-tuyet doi
bang mot hang so (da z-score trong LMM). Khong anh huong ket luan; khong hieu chinh de giu thuat toan don gian.

Bien moi truong: PREPRO_ROOT (mac dinh nhu multiverse_features), PSD_OUT_ROOT, MT_BANDWIDTH (Hz, mac dinh 2.0).
"""
import os, sys
import numpy as np
import multiverse_features as MF

MT_BANDWIDTH = float(os.environ.get("MT_BANDWIDTH", "2.0"))
OUT_ROOT = os.environ.get("PSD_OUT_ROOT", MF.OUT_ROOT)
VARIANTS = ["welch_mean", "welch_median", "mt_mean", "mt_median"]


def _per_epoch_psd(epochs, kind):
    """-> freqs, array (n_epochs, n_ch, n_freq)."""
    if kind == "welch":
        sfreq = epochs.info["sfreq"]
        n_fft = min(int(round(MF.WELCH_WIN_SEC * sfreq)), epochs.get_data().shape[-1])
        n_overlap = int(round(n_fft * MF.WELCH_OVERLAP_FRAC))
        psd = epochs.compute_psd(method="welch", fmin=0.5, fmax=45.0, n_fft=n_fft, n_overlap=n_overlap,
                                 window=MF.WELCH_WINDOW, average="mean", verbose=False)
    elif kind == "mt":
        psd = epochs.compute_psd(method="multitaper", fmin=0.5, fmax=45.0, bandwidth=MT_BANDWIDTH,
                                 adaptive=False, low_bias=True, normalization="full", verbose=False)
    else:
        raise ValueError(kind)
    return psd.freqs, psd.get_data()


def make_psd_fn(variant):
    kind, agg = variant.split("_")
    f = np.mean if agg == "mean" else np.median
    def compute(epochs):
        freqs, data = _per_epoch_psd(epochs, kind)
        return freqs, f(data, axis=0)          # (n_ch, n_freq) - phan con lai cua MF lay trung binh qua kenh
    return compute


def run_variant(variant):
    import pandas as pd
    MF.compute_welch_psd = make_psd_fn(variant)     # ham MF goi theo ten toan cuc -> thay duoc
    out = os.path.join(OUT_ROOT, f"Features_PSD_{variant}")
    os.makedirs(out, exist_ok=True)
    fails = []
    for ds in MF.DATASETS:
        for e in MF.EPOCH_MODES:
            for r in MF.REF_MODES:
                rows, cache, f = MF.extract_band_power_for_branch(ds, e, r)
                fails += f
                pd.DataFrame(rows).to_csv(os.path.join(out, f"band_power_global_{ds}_{e}_{r}.csv"), index=False)
                for tag in MF.SPECPARAM_FREQ_RANGES:
                    sp = pd.DataFrame(MF.extract_specparam_for_branch(ds, e, r, tag, cache))
                    sp.to_csv(os.path.join(out, f"specparam_fixed_{ds}_{e}_{r}_{tag}.csv"), index=False)
    if fails:
        pd.DataFrame(fails).to_csv(os.path.join(out, "extraction_failures.csv"), index=False)
    print(f"[{variant}] xong -> {out}")


if __name__ == "__main__":
    todo = sys.argv[1:] or VARIANTS
    bad = [v for v in todo if v not in VARIANTS]
    if bad:
        sys.exit(f"Bien the khong hop le: {bad}. Hop le: {VARIANTS}")
    for v in todo:
        run_variant(v)
