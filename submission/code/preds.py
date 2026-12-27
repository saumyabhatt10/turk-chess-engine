# Run from the project root: .venv\Scripts\python.exe submission\code\<script>.py
import numpy as np, pandas as pd, xgboost as xgb, matplotlib, json
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys; sys.path.insert(0, "elo"); import train as T
T.INPUT_FILE="data/features.csv.gz"; T.DEVICE="cpu"; xgb.set_config(verbosity=0)
data=T.load_data(); train,test=T.split_by_game(data)
m=T.make_models()["gradient_boosting"]; m.fit(train,train[T.TARGET]); p=m.predict(test)
t=test.copy(); t["pred"]=p; t["err"]=t.pred-t.elo; t["abs"]=t.err.abs()
print("MAE",t["abs"].mean())
out={}
out["by_speed"]=t.groupby("speed")["abs"].mean().round(1).to_dict()
out["by_length"]={str(k):v for k,v in t.groupby(pd.cut(t.moves,[0,20,30,40,60,400]),observed=True)["abs"].mean().round(1).to_dict().items()}
out["by_endgame"]={("no endgame" if k else "reached endgame"):v for k,v in t.groupby(t.acpl_endgame.isna())["abs"].mean().round(1).to_dict().items()}
out["by_time_loss"]=t.groupby("lost_on_time")["abs"].mean().round(1).to_dict()
out["by_score"]=t.groupby("score")["abs"].mean().round(1).to_dict()
out["share_within_200"]=float((t["abs"]<=200).mean()); out["share_within_400"]=float((t["abs"]<=400).mean()); out["share_over_600"]=float((t["abs"]>600).mean())
big=t[t["abs"]>600]
out["big_err_n"]=len(big); out["big_over_pred_share"]=float((big.err>0).mean())
out["big_mean_true"]=float(big.elo.mean()); out["all_mean_true"]=float(t.elo.mean())
out["big_vs_all"]={c:[round(float(big[c].mean()),3),round(float(t[c].mean()),3)] for c in ["acpl_opening","opp_acpl","moves","blunder_rate","lost_on_time","near_best_rate"]}
b=t.groupby((t.elo//200)*200).agg(bias=("err","mean")).round(0)["bias"].to_dict(); out["bias_by_band"]={int(k):v for k,v in b.items()}
# slope
out["slope"]=float(np.polyfit(t.elo,t.pred,1)[0])
json.dump(out,open("preds_summary.json","w"),indent=1,default=str); print(json.dumps(out,indent=1,default=str))
C="#2a78d6"
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#8a8985","axes.labelcolor":"#52514e","xtick.color":"#52514e","ytick.color":"#52514e","axes.titleweight":"bold","axes.titlesize":11})
f,axs=plt.subplots(1,2,figsize=(10,4))
hb=axs[0].hexbin(t.elo,t.pred,gridsize=60,cmap="Blues",mincnt=1,bins="log",extent=(400,3400,400,3400)); axs[0].plot([400,3400],[400,3400],color="#e34948",lw=1.2,ls="--",label="perfect prediction")
axs[0].set_xlabel("True rating"); axs[0].set_ylabel("Predicted rating"); axs[0].set_title("Predicted vs actual (test set, GB)"); axs[0].legend(frameon=False,loc="upper left",fontsize=8); f.colorbar(hb,ax=axs[0],label="rows (log)")
bb=pd.Series(out["bias_by_band"]); bb=bb[bb.index<=3200]
axs[1].bar(bb.index+100,bb.values,width=160,color=["#e34948" if v<0 else C for v in bb.values]); axs[1].axhline(0,color="#8a8985",lw=0.8)
axs[1].set_xlabel("True rating (200-pt band)"); axs[1].set_ylabel("Mean (predicted − true)"); axs[1].set_title("Bias by band: pulled toward the middle"); axs[1].grid(axis="y",color="#e6e5e1",lw=0.6); axs[1].set_axisbelow(True)
f.tight_layout(); f.savefig("submission/figures/mle_pred_vs_actual.png",dpi=170)
