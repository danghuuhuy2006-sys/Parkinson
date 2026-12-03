import pandas as pd, numpy as np
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

L = pd.read_csv(r"C:\Users\PC\Downloads\Parkinson\multiverse_results_long.csv")
S = pd.read_csv(r"C:\Users\PC\Downloads\Parkinson\multiverse_specification_curve.csv")
INK, MUTED, GRID = "#1f2933", "#6b7280", "#e5e7eb"
cmap = LinearSegmentedColormap.from_list("div", ["#b45309", "#f3f4f6", "#1d4ed8"])  # cam <- xám -> xanh
LIM = 1.0
PRE = [("strict","avg"),("strict","orig"),("loose","avg"),("loose","orig")]
FREQ = ["1-40","3-40"]
COMPS = [("PD_OFF_vs_Control","PD_OFF vs Control"),("PD_ON_vs_Control","PD_ON vs Control"),("PD_ON_vs_PD_OFF","PD_ON vs PD_OFF")]
FEATS = [("band_power",f,n) for f,n in [("delta_rel","delta"),("theta_slow_rel","theta chậm"),("theta_fast_rel","theta nhanh"),("alpha_rel","alpha"),("beta_low_rel","beta thấp"),("beta_high_rel","beta cao")]] + \
        [("specparam",f,n) for f,n in [("exponent","exponent"),("offset","offset"),("alpha_peak_cf","đỉnh alpha: tần số"),("alpha_peak_pw","đỉnh alpha: công suất"),("alpha_peak_bw","đỉnh alpha: độ rộng")]]
fig, axes = plt.subplots(1, 2, figsize=(14, 12.5), sharey=True)
rows = []
for ci,(cname,clab) in enumerate(COMPS):
    for vg,f,n in FEATS: rows.append((cname,clab,vg,f,n))
nrow = len(rows)
for ax, ds in zip(axes, ["UNM","UCSD"]):
    for r,(cname,clab,vg,f,n) in enumerate(rows):
        y = nrow-1-r
        d = L[(L.dataset==ds)&(L.comparison==cname)&(L.feature==f)]
        for pi,(em,rm) in enumerate(PRE):
            for fi,ft in enumerate(FREQ):
                x = pi*2+fi
                if vg=="band_power":
                    q = d[(d.epoch_mode==em)&(d.ref_mode==rm)]
                    if fi==1: continue
                    width = 2
                else:
                    q = d[(d.epoch_mode==em)&(d.ref_mode==rm)&(d.specparam_freq_range==ft)]
                    width = 1
                if len(q)==0 or pd.isna(q.effect_size.iloc[0]):
                    ax.add_patch(Rectangle((x,y),width,1,facecolor="white",edgecolor="#d1d5db",lw=0.6,hatch="////")); continue
                es = float(q.effect_size.iloc[0]); sig = bool(q.significant_fdr.iloc[0])
                ax.add_patch(Rectangle((x,y),width,1,facecolor=cmap((np.clip(es,-LIM,LIM)+LIM)/(2*LIM)),edgecolor="white",lw=1.2))
                if sig: ax.plot(x+width/2,y+0.5,"o",ms=5.5,mfc=INK,mec="white",mew=0.8)
        # robust marker
        s = S[(S.dataset==ds)&(S.comparison==cname)&(S.feature==f)]
        if len(s) and bool(s.robust_finding.iloc[0]):
            ax.text(8.25,y+0.5,"★",va="center",ha="left",fontsize=11,color=INK)
    for k in range(0,nrow+1,len(FEATS)): ax.axhline(k,color=INK,lw=1.0)
    ax.axhline(nrow-len(FEATS)-0.0+0, color=INK, lw=1.0)
    for pi in range(1,4): ax.axvline(pi*2,color="white",lw=3)
    ax.set_xlim(0,8.8); ax.set_ylim(0,nrow)
    ax.set_xticks([i+0.5 for i in range(8)])
    ax.set_xticklabels([ft for _ in PRE for ft in FREQ],fontsize=8,color=MUTED)
    ax.xaxis.tick_top()
    for pi,(em,rm) in enumerate(PRE):
        ax.text(pi*2+1,nrow+1.9,f"{em}\n{'average' if rm=='avg' else 'original'}",ha="center",va="bottom",fontsize=9,color=INK)
    ax.text(0,nrow+5.2,f"{ds}  (n = {'25 Control, 25 cặp ON/OFF' if ds=='UNM' else '16 Control, 15 cặp ON/OFF'})",fontsize=11.5,fontweight="bold",color=INK,ha="left",va="bottom")
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(length=0)
axes[0].set_yticks([nrow-1-r+0.5 for r in range(nrow)])
axes[0].set_yticklabels([r[4] for r in rows],fontsize=8.5,color=INK)
for ci,(cname,clab) in enumerate(COMPS):
    ymid = nrow-ci*len(FEATS)-len(FEATS)/2
    axes[0].text(-3.1,ymid,clab,rotation=90,ha="center",va="center",fontsize=10,fontweight="bold",color=INK,transform=axes[0].transData)
fig.suptitle("Specification curve: hiệu ứng (Cohen's d) qua các nhánh phân tích đa vũ trụ",x=0.02,ha="left",fontsize=13,color=INK,y=0.995)
sm = plt.cm.ScalarMappable(cmap=cmap,norm=plt.Normalize(-LIM,LIM))
cax = fig.add_axes([0.38,0.06,0.30,0.010])
cb = fig.colorbar(sm,cax=cax,orientation="horizontal")
cb.set_label("Hiệu ứng d  (xanh: nhóm đầu cao hơn; cam: thấp hơn; cắt ở ±1)",fontsize=9,color=INK)
cb.outline.set_visible(False); cb.ax.tick_params(labelsize=8,length=0)
fig.text(0.02,0.015,"●  q < 0,05 sau BH-FDR trong nhánh đó     ★  phát hiện ổn định (≥ 75% nhánh có ý nghĩa, cùng hướng)     Band power không phụ thuộc dải fit nên mỗi ô rộng gấp đôi (4 nhánh); specparam có 8 nhánh.",fontsize=8,color=MUTED)
fig.subplots_adjust(left=0.17,right=0.97,top=0.84,bottom=0.12,wspace=0.08)
save_path = os.path.join(r"C:\Users\PC\Downloads\Parkinson", "spec_curve.png")
fig.savefig(save_path,dpi=200,facecolor="white")