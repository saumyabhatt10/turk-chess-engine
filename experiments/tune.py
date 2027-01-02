# Run from the project root: .venv\Scripts\python.exe experiments\<script>.py
"""Hyperparameter tuning with 3-fold GroupKFold cross-validation (by game),
on a sample of the training split only. The test split is touched once,
at the end, to score the tuned models. Reuses train.py's split, features
and preprocessing so the numbers are comparable with results/model_scores.csv."""
import json, time, random, sys
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
import sys; sys.path.insert(0, "elo"); import train as T
T.INPUT_FILE = "data/features.csv.gz"
xgb.set_config(verbosity=0)
rng = random.Random(42)
data = T.load_data(); train, test = T.split_by_game(data)
games = train.game_id.unique(); np.random.default_rng(42).shuffle(games)
sample = train[train.game_id.isin(set(games[:60000]))]
print("train", len(train), "test", len(test), "tuning sample", len(sample), flush=True)
cv = GroupKFold(n_splits=3)
folds = list(cv.split(sample, groups=sample.game_id))
def cv_mae(make):
    m=[]
    for tr,va in folds:
        p=make(); p.fit(sample.iloc[tr], sample.iloc[tr][T.TARGET])
        m.append(mean_absolute_error(sample.iloc[va][T.TARGET], p.predict(sample.iloc[va])))
    return float(np.mean(m)), float(np.std(m))
def ridge(a): return Pipeline([("prep",T.make_preprocessor(True)),("model",Ridge(alpha=a))])
def rf(p, trees=100): return Pipeline([("prep",T.make_preprocessor(False)),("model",xgb.XGBRegressor(n_estimators=1,num_parallel_tree=trees,learning_rate=1.0,subsample=0.8,tree_method="hist",n_jobs=4,random_state=42,**p))])
def gb(p): return Pipeline([("prep",T.make_preprocessor(False)),("model",xgb.XGBRegressor(tree_method="hist",n_jobs=4,random_state=42,reg_lambda=1.0,**p))])
out={"cv":"GroupKFold(3) by game on 60,000 training games","ridge":[],"random_forest":[],"gradient_boosting":[]}
for a in [0.01,0.1,1,10,100,1000,10000]:
    s=cv_mae(lambda: ridge(a)); out["ridge"].append({"alpha":a,"cv_mae":s[0],"cv_std":s[1]}); print("ridge",a,s,flush=True)
rf_space=dict(max_depth=[8,12,16],min_child_weight=[5,20,50],colsample_bynode=[0.3,0.5,0.8])
rf_cfgs=[{"max_depth":12,"min_child_weight":20,"colsample_bynode":0.5}]+[{k:rng.choice(v) for k,v in rf_space.items()} for _ in range(7)]
for p in rf_cfgs:
    t=time.time(); s=cv_mae(lambda: rf(p)); out["random_forest"].append({**p,"cv_mae":s[0],"cv_std":s[1]}); print("rf",p,s,round(time.time()-t),flush=True)
gb_space=dict(n_estimators=[400,800,1200],learning_rate=[0.03,0.05,0.1],max_depth=[6,8,10],min_child_weight=[5,20,50],subsample=[0.7,0.8,1.0],colsample_bytree=[0.6,0.8,1.0])
gb_cfgs=[{"n_estimators":800,"learning_rate":0.05,"max_depth":8,"min_child_weight":20,"subsample":0.8,"colsample_bytree":0.8}]+[{k:rng.choice(v) for k,v in gb_space.items()} for _ in range(9)]
for p in gb_cfgs:
    t=time.time(); s=cv_mae(lambda: gb(p)); out["gradient_boosting"].append({**p,"cv_mae":s[0],"cv_std":s[1]}); print("gb",p,s,round(time.time()-t),flush=True)
json.dump(out,open("experiments/tuning_results.json","w"),indent=1)
best={k:min(out[k],key=lambda r:r["cv_mae"]) for k in ["ridge","random_forest","gradient_boosting"]}
print("BEST",best,flush=True)
strip=lambda r:{k:v for k,v in r.items() if k not in("cv_mae","cv_std")}
final={}
for name,make in [("ridge",lambda:ridge(best["ridge"]["alpha"])),("random_forest",lambda:rf(strip(best["random_forest"]),300)),("gradient_boosting",lambda:gb(strip(best["gradient_boosting"])))]:
    t=time.time(); m=make(); m.fit(train,train[T.TARGET]); pr=m.predict(test); s=T.scores(test[T.TARGET],pr); s["seconds"]=round(time.time()-t); final[name]=s; print("TEST",name,s,flush=True)
out["best"]=best; out["test_tuned"]=final
json.dump(out,open("experiments/tuning_results.json","w"),indent=1)
print("DONE",flush=True)
