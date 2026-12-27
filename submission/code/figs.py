# Run from the project root: .venv\Scripts\python.exe submission\code\<script>.py
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
U=""; O="submission/figures/"  # run from the project root
C=["#2a78d6","#eb6834","#1baf7a","#eda100","#e87ba4","#008300","#6250d6","#e34948"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,
 "axes.edgecolor":"#8a8985","axes.labelcolor":"#52514e","xtick.color":"#52514e","ytick.color":"#52514e",
 "axes.grid":True,"grid.color":"#e6e5e1","grid.linewidth":0.6,"axes.axisbelow":True,"figure.facecolor":"white",
 "axes.titleweight":"bold","axes.titlesize":11,"legend.frameon":False,"lines.linewidth":2})
def save(f,n): f.tight_layout(); f.savefig(O+n,dpi=170); plt.close(f)
# ---------- MLE ----------
d=pd.read_csv(U+"data/features.csv.gz",usecols=["elo","time_control","acpl_opening","acpl_middlegame","opp_acpl","time_first10","near_best_rate","blunder_rate","time_per_move","moves","acpl","accuracy","median_cpl","opp_accuracy","plies","capture_rate","check_rate","castled_move","time_per_move_std","time_trouble_rate","clock_left_end","mistake_rate","inaccuracy_rate","acpl_endgame"])
w=pd.read_csv(U+"recon_output/whiteelo.csv")
f,ax=plt.subplots(figsize=(7.5,3.4)); bins=np.arange(400,3500,50)
h,_=np.histogram(w.WhiteElo,bins=bins,weights=w.Games); ax.step(bins[:-1],h/h.sum()*100,where="post",color=C[0],label="Full July 2026 dump (White ratings, 89.3M games)")
h2,_=np.histogram(d.elo,bins=bins); ax.step(bins[:-1],h2/h2.sum()*100,where="post",color=C[1],label="Rating-balanced training subset (1.03M rows)")
ax.set_xlabel("Lichess rating"); ax.set_ylabel("% of rows per 50-pt bin"); ax.set_title("Rating distribution before and after balanced sampling"); ax.legend(loc="upper right",fontsize=8.5)
save(f,"mle_rating_distribution.png")
tc=pd.read_csv(U+"recon_output/timecontrol.csv").head(10)
f,ax=plt.subplots(figsize=(7,3.2)); cols=[C[0] if t in("60+0","180+0","300+0","600+0","180+2") else "#b4b2ab" for t in tc.TimeControl]
ax.bar(tc.TimeControl,tc.Games/1e6,color=cols,width=0.7); ax.set_ylabel("Games (millions)"); ax.set_title("Top 10 time controls in the dump (blue = kept, 79.5% of games)")
for i,v in enumerate(tc.Games/1e6): ax.text(i,v+0.3,f"{v:.1f}",ha="center",fontsize=8,color="#52514e")
ax.grid(axis="x",visible=False); save(f,"mle_time_controls.png")
d["band"]=(d.elo//100*100).clip(600,2800)
feats=[("acpl_opening","Opening ACPL (moves 1–10)"),("opp_acpl","Opponent ACPL"),("near_best_rate","Near-best move rate"),("time_first10","Time per opening move (fraction)")]
f,axs=plt.subplots(2,2,figsize=(8,5.2))
for a,(c,t) in zip(axs.flat,feats):
    g=d.groupby("band")[c]; m=g.median(); q1=g.quantile(.25); q3=g.quantile(.75)
    a.fill_between(m.index,q1,q3,color=C[0],alpha=0.18,lw=0); a.plot(m.index,m,color=C[0]); a.set_title(t,fontsize=10); a.set_xlabel("Rating band")
fig_note="line = median, band = interquartile range"; f.suptitle("Key features vs rating ("+fig_note+")",fontweight="bold",fontsize=11); save(f,"mle_features_vs_rating.png")
num=[c for c in d.columns if c not in("elo","time_control","band")]
cr=d[num+["elo"]].corr()["elo"].drop("elo").sort_values()
f,ax=plt.subplots(figsize=(7,5.5)); ax.barh(cr.index,cr.values,color=[C[7] if v<0 else C[0] for v in cr.values],height=0.65)
ax.axvline(0,color="#8a8985",lw=0.8); ax.set_xlabel("Pearson r with rating"); ax.set_title("Correlation of each numeric feature with rating"); ax.grid(axis="y",visible=False); save(f,"mle_correlations.png")
cm=d[["acpl","accuracy","acpl_opening","acpl_middlegame","median_cpl","near_best_rate","opp_acpl","opp_accuracy","moves","plies","time_per_move","time_per_move_std"]].corr()
f,ax=plt.subplots(figsize=(6.6,5.6)); im=ax.imshow(cm,cmap="RdBu_r",vmin=-1,vmax=1); ax.set_xticks(range(len(cm)),cm.columns,rotation=60,ha="right",fontsize=8); ax.set_yticks(range(len(cm)),cm.columns,fontsize=8); ax.grid(False)
for i in range(len(cm)):
    for j in range(len(cm)): ax.text(j,i,f"{cm.iloc[i,j]:.2f}",ha="center",va="center",fontsize=6.5,color="white" if abs(cm.iloc[i,j])>0.6 else "#0b0b0b")
f.colorbar(im,fraction=0.04); ax.set_title("Correlation among candidate features (redundancy check)"); save(f,"mle_redundancy_heatmap.png")
ms=pd.read_csv(U+"results/model_scores.csv"); models=["baseline_mean","linear","ridge","random_forest","gradient_boosting"]; names=["Baseline (mean)","Linear","Ridge","Random forest","Gradient boosting"]
f,ax=plt.subplots(figsize=(8,3.6)); groups=["all","bullet","blitz","rapid"]; x=np.arange(4); bw=0.16
for i,(m,n) in enumerate(zip(models,names)):
    v=[ms[(ms.group==g)&(ms.model==m)].MAE.iloc[0] for g in groups]; ax.bar(x+(i-2)*bw,v,bw*0.88,color=C[i],label=n)
ax.set_xticks(x,["All time controls","Bullet","Blitz","Rapid"]); ax.set_ylabel("Test MAE (Elo)"); ax.set_title("Test-set MAE by model and speed group (lower is better)"); ax.legend(ncol=5,fontsize=8,loc="upper center",bbox_to_anchor=(0.5,-0.12)); ax.grid(axis="x",visible=False)
save(f,"mle_model_comparison.png")
eb=pd.read_csv(U+"results/error_by_rating_band.csv"); eb=eb[(eb.group=="all")&(eb.rating_band<=3200)]
f,ax=plt.subplots(figsize=(7.5,3.6))
for i,(m,n) in enumerate(zip(models,names)):
    s=eb[eb.model==m]; ax.plot(s.rating_band+100,s["mean"],color=C[i],label=n,marker="o",ms=3.5)
ax.set_ylim(0,1300); ax.set_xlabel("True rating (200-pt band)"); ax.set_ylabel("Test MAE (Elo)"); ax.set_title("Error by rating band, all time controls"); ax.legend(fontsize=8,ncol=2)
save(f,"mle_error_by_band.png")
lc=pd.read_csv(U+"results/learning_curve.csv")
f,ax=plt.subplots(figsize=(6,3.2)); ax.plot(lc.train_rows,lc.MAE,color=C[0],marker="o"); ax.set_xscale("log"); ax.set_xlabel("Training rows (log scale)"); ax.set_ylabel("Test MAE (Elo)"); ax.set_title("Learning curve, gradient boosting")
for r,v in zip(lc.train_rows,lc.MAE): ax.annotate(f"{v:.0f}",(r,v),textcoords="offset points",xytext=(0,7),ha="center",fontsize=8,color="#52514e")
save(f,"mle_learning_curve.png")
fi=pd.read_csv(U+"results/feature_importance.csv").head(12)[::-1]
f,ax=plt.subplots(figsize=(6.5,4)); ax.barh(fi.feature,fi["importance_%"],color=C[0],height=0.65); ax.set_xlabel("Share of total gain (%)"); ax.set_title("Gradient boosting feature importance (top 12)"); ax.grid(axis="y",visible=False)
for i,v in enumerate(fi["importance_%"]): ax.text(v+0.4,i,f"{v:.1f}",va="center",fontsize=8,color="#52514e")
save(f,"mle_feature_importance.png")
rc=pd.read_csv(U+"results/ridge_coefficients.csv").sort_values("elo_per_sd")
f,ax=plt.subplots(figsize=(6.5,5)); ax.barh(rc.feature,rc.elo_per_sd,color=[C[7] if v<0 else C[0] for v in rc.elo_per_sd],height=0.65); ax.axvline(0,color="#8a8985",lw=0.8); ax.set_xlabel("Elo per +1 SD of the feature"); ax.set_title("Ridge coefficients (standardised features)"); ax.grid(axis="y",visible=False); save(f,"mle_ridge_coefficients.png")
# ---------- FAI ----------
b=json.load(open(U+"results/engine_benchmark.json"))["nodes_by_depth"]
algs=["Minimax","Alpha-beta","+ Move ordering","+ Quiescence","+ Transposition table"]
for key,lab,fn in [("nodes","Nodes searched (log scale)","fai_nodes_vs_depth.png"),("seconds","Time (s, log scale)","fai_time_vs_depth.png")]:
    f,axs=plt.subplots(1,3,figsize=(10,3.6),sharey=True)
    for a,(pos,dd) in zip(axs,b.items()):
        for i,al in enumerate(algs):
            r=dd[al]; a.plot([x["depth"] for x in r],[max(x[key],1e-3) for x in r],color=C[i],marker="o",ms=4,label=al)
        a.set_yscale("log"); a.set_title(pos,fontsize=10); a.set_xlabel("Search depth (plies)"); a.set_xticks([1,2,3,4,5])
    axs[0].set_ylabel(lab); h,lb=axs[0].get_legend_handles_labels(); f.legend(h,lb,fontsize=8,loc="lower center",ncol=5); f.subplots_adjust(bottom=0.25)
    f.suptitle(("Nodes" if key=="nodes" else "Run time")+" vs depth for each search version",fontweight="bold",fontsize=11); f.tight_layout(rect=(0,0.08,1,1)); f.savefig(O+fn,dpi=170); plt.close(f)
f,ax=plt.subplots(figsize=(7.5,3.4)); x=np.arange(3); bw=0.2
for i,al in enumerate(algs[1:]):
    v=[100*dd[al][3]["nodes"]/dd["Minimax"][3]["nodes"] for dd in b.values()]; ax.bar(x+(i-1.5)*bw,v,bw*0.88,color=C[i+1],label=al)
    for xx,vv in zip(x+(i-1.5)*bw,v): ax.text(xx,vv+0.08,f"{vv:.1f}%",ha="center",fontsize=7,color="#52514e")
ax.set_xticks(x,list(b.keys())); ax.set_ylabel("Nodes searched, % of minimax"); ax.set_title("Nodes still searched at depth 4, as % of plain minimax (lower = more pruning)"); ax.legend(fontsize=8,ncol=4,loc="upper center",bbox_to_anchor=(0.5,-0.12)); ax.grid(axis="x",visible=False)
save(f,"fai_pruning_efficiency.png")
l=json.load(open(U+"results/arena/ladder-main.json"))
f,axs=plt.subplots(1,2,figsize=(10,3.6))
elos=[1320,1600,1900,2200]
for i,lv in enumerate(["1","2","3"]):
    s=l["summary"][lv]; axs[0].plot(elos,[s["per_elo"][str(e)]["score"]*100 for e in elos],color=C[i],marker="o",label=f"Level {lv} ({[0.1,0.5,1.5][i]} s/move)")
axs[0].axhline(50,color="#8a8985",lw=0.8,ls="--"); axs[0].set_xticks(elos); axs[0].set_xlabel("Stockfish UCI_Elo"); axs[0].set_ylabel("Turk score (%)"); axs[0].set_title("Turk's score vs Stockfish (6 games each)"); axs[0].legend(fontsize=8)
for i,lv in enumerate(["1","2","3"]):
    s=l["summary"][lv]; axs[1].errorbar(i-0.08,s["rating"],yerr=[[s["rating"]-s["low"]],[s["high"]-s["rating"]]],fmt="o",color=C[0],capsize=4,label="Max-likelihood rating (95% range)" if i==0 else None)
    axs[1].plot(i+0.08,s["predicted_turk_mean"],"s",color=C[1],ms=7,label="Our Elo predictor (moves only)" if i==0 else None)
axs[1].set_xticks([0,1,2],["Level 1","Level 2","Level 3"]); axs[1].set_ylabel("Rating"); axs[1].set_title("Turk's rating per level"); axs[1].legend(fontsize=8,loc="upper left"); axs[1].grid(axis="x",visible=False)
save(f,"fai_strength_ladder.png")
t=json.load(open(U+"results/turk_vs_stockfish.json"))["rows"]; cp=np.array([r["cp_loss"] for r in t])
f,axs=plt.subplots(1,2,figsize=(10,3.6))
se=np.array([r["stockfish_eval"] for r in t]); te=np.array([r["turk_eval"] for r in t]); ts=np.array([r["turk_search_eval"] for r in t])
clip=lambda a:np.clip(a,-1000,1000)
axs[0].scatter(clip(se),clip(te),s=12,color=C[1],alpha=0.7,label="Static eval (r = 0.76)",edgecolor="white",lw=0.4)
axs[0].scatter(clip(se),clip(ts),s=12,color=C[0],alpha=0.7,label="After 0.5 s search (r = 0.95)",edgecolor="white",lw=0.4)
axs[0].plot([-1000,1000],[-1000,1000],color="#8a8985",lw=0.8,ls="--"); axs[0].set_xlabel("Stockfish depth-14 eval (cp)"); axs[0].set_ylabel("Turk eval (cp)"); axs[0].set_title("Turk vs Stockfish evaluation, 200 positions"); axs[0].legend(fontsize=8)
bins=[0,1,10,25,50,100,200,2000]; h,_=np.histogram(cp,bins=bins); lab=["0","1–9","10–24","25–49","50–99","100–199","200+"]
axs[1].bar(lab,h/len(cp)*100,color=C[0],width=0.7); axs[1].set_xlabel("Centipawns lost vs Stockfish's best move"); axs[1].set_ylabel("% of positions"); axs[1].set_title("Cost of Turk's chosen move"); axs[1].grid(axis="x",visible=False)
for i,v in enumerate(h/len(cp)*100): axs[1].text(i,v+0.8,f"{v:.0f}%",ha="center",fontsize=8,color="#52514e")
save(f,"fai_accuracy_vs_stockfish.png")
print("ok", len(cp), (cp==0).mean(), np.mean(cp))
