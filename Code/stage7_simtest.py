"""Kiem tra phan loai tren du lieu mo phong: (a) khong tin hieu -> AUC~0.5, p hoan vi ~U(0,1); (b) co tin hieu -> AUC cao, p nho;
(c) 'ro ri muc epoch' (kiem tra cho thay chia epoch thoi phong the nao)."""
import numpy as np
from stage7_classify import *
rng = np.random.default_rng(1); p, n = 11, 25
print("(a) null, 20 lan:"); ps = []
for k in range(20):
    U = rng.normal(size=(n, p)); r = run_set(U, 200, rng); ps.append(r["p_perm"])
print("   p_perm: mean %.2f, frac<0.05 = %.2f  (ky vong ~0.5, ~0.05)" % (np.mean(ps), np.mean(np.array(ps) < 0.05)))
print("(b) cong suat: accuracy LOSO TB (60 lan) khi 1 dac trung dich d SD, n=25 cap, p=11 dac trung:")
for d in (0.0, 0.5, 1.0, 2.0):
    acc = []
    for k in range(60):
        U = rng.normal(size=(n, p)); U[:, 0] += d; acc.append((loso_scores(U, np.ones(n)) > 0).mean())
    print("   d=%.1f -> acc %.3f  (ly thuyet toi da ~ %.3f)" % (d, np.mean(acc), __import__("scipy.stats", fromlist=["norm"]).norm.cdf(d)))
print("(c) 1 lan chay day du voi d=1.5:")
U = rng.normal(size=(n, p)); U[:, 0] += 1.5; r = run_set(U, 300, rng); print("  ", {k: round(v, 3) for k, v in r.items()})
print("(d) cheo dataset (d=1.5 chung, UNM->UCSD, 15 cap):")
UA = rng.normal(size=(25, p)); UA[:, 0] += 1.5; UB = rng.normal(size=(15, p)); UB[:, 0] += 1.5
print("  ", {k: round(v, 3) for k, v in summarize(cross_scores(UA, np.ones(25), UB, np.ones(15)), rng).items()})
