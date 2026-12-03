Stage 7 (tham do, post hoc) - dat CUNG THU MUC voi cac file stage6_*.py (stage6_common.py, stage6_lmm.py)
1) python stage7_nl_extract.py strict_avg          (them strict_orig loose_avg loose_orig neu muon do ben vung; NO_LZ=1 de chay nhanh)
2) python stage7_nl_lmm.py                          -> Stage7_Outputs/nl_lmm_*.csv
3) python stage7_classify.py --nperm 1000           -> classify_within_med_strict_avg.csv
   python stage7_classify.py --nperm 1000 --label order   (kiem tra troi theo thu tu phien; AUC order ~ AUC med => nghi drift)
   python stage7_classify.py --nperm 1000 --cross   (UNM->UCSD va nguoc lai)
Moi truong: FEAT_DIR (Features_Multiverse), NL_DIR (Features_NL), S7_OUT, PREPRO_ROOT, UNM_PARTICIPANTS, UCSD_PARTICIPANTS
stage7_simtest.py: kiem tra phan loai tren du lieu mo phong (khong can du lieu that).
