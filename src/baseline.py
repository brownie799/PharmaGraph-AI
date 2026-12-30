import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, roc_auc_score
from xgboost import XGBRegressor, XGBClassifier
from .molecular import morgan_fingerprint

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True); p.add_argument("--smiles-col",default="smiles")
    p.add_argument("--target-col",default="label"); p.add_argument("--task",choices=["regression","classification"],default="regression")
    p.add_argument("--out",default="artifacts"); a=p.parse_args()
    df=pd.read_csv(a.data).dropna(subset=[a.smiles_col,a.target_col])
    X=[]; y=[]
    for s,t in zip(df[a.smiles_col],df[a.target_col]):
        fp=morgan_fingerprint(str(s))
        if fp is not None: X.append(fp); y.append(float(t))
    X=np.asarray(X); y=np.asarray(y)
    xtr,xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
    model=(XGBRegressor(n_estimators=500,max_depth=6,learning_rate=.04,subsample=.8,colsample_bytree=.8)
           if a.task=="regression" else XGBClassifier(n_estimators=500,max_depth=6,learning_rate=.04,eval_metric="logloss"))
    model.fit(xtr,ytr); pred=model.predict(xte)
    if a.task=="regression":
        m={"rmse":mean_squared_error(yte,pred)**.5,"mae":mean_absolute_error(yte,pred),"r2":r2_score(yte,pred)}
    else:
        prob=model.predict_proba(xte)[:,1]
        try: auc=roc_auc_score(yte,prob)
        except ValueError: auc=None
        m={"roc_auc":auc}
    Path(a.out).mkdir(exist_ok=True,parents=True)
    model.save_model(str(Path(a.out)/"xgb_baseline.json"))
    (Path(a.out)/"baseline_metrics.json").write_text(json.dumps(m,indent=2))
    print(m)
if __name__=="__main__": main()
