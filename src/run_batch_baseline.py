#!/usr/bin/env python3
"""Chronological batch Random Forest baseline on a bounded deterministic sample."""
import argparse, csv, json, math, time
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split

def num(v):
    try:
        x=float(v); return x if math.isfinite(x) else 0.0
    except (ValueError,TypeError): return 0.0

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",default="data_prepared/chronological.csv")
    ap.add_argument("--out",default="results/batch_random_forest.json")
    ap.add_argument("--max-rows",type=int,default=150000)
    ap.add_argument("--trees",type=int,default=100)
    args=ap.parse_args()
    with open(args.data,newline="",encoding="utf-8") as f:
        reader=csv.DictReader(f); fields=reader.fieldnames
        label=next(c for c in fields if c.lower().strip() in {"label","class","target"})
        excluded={label,"__sort_ts","__source_order","Timestamp","Flow ID","Src IP","Dst IP","Source IP","Destination IP","Src Port","Dst Port"}
        features=[c for c in fields if c not in excluded]
        X=[]; y=[]
        for row in reader:
            if not (row.get(label) or "").strip(): continue
            X.append([num(row.get(c)) for c in features]); y.append(row[label].strip())
            if len(y)>=args.max_rows: break
    if len(y)<20: raise SystemExit("Not enough rows for baseline.")
    # Chronological split: no random shuffling.
    cut=int(len(y)*0.7)
    Xtr,Xte=np.asarray(X[:cut],dtype=np.float32),np.asarray(X[cut:],dtype=np.float32)
    ytr,yte=np.asarray(y[:cut]),np.asarray(y[cut:])
    model=RandomForestClassifier(n_estimators=args.trees,random_state=42,n_jobs=-1,
                                 class_weight="balanced_subsample",max_features="sqrt")
    t=time.perf_counter(); model.fit(Xtr,ytr); fit_s=time.perf_counter()-t
    t=time.perf_counter(); pred=model.predict(Xte); predict_s=time.perf_counter()-t
    labels=sorted(set(yte)|set(pred))
    result={"model":"sklearn.RandomForestClassifier","rows_sampled":len(y),
            "train_rows":len(ytr),"test_rows":len(yte),"features":features,
            "accuracy":float(accuracy_score(yte,pred)),
            "macro_f1":float(f1_score(yte,pred,average="macro",zero_division=0)),
            "per_class_recall":{str(k):float(v) for k,v in zip(labels,recall_score(yte,pred,labels=labels,average=None,zero_division=0))},
            "fit_seconds":fit_s,"predict_seconds":predict_s,"trees":args.trees,
            "split":"first 70% train, following 30% test; chronological order",
            "sampling_note":f"First {args.max_rows} rows only; increase max-rows if RAM permits.",
            "experiment_status":"completed"}
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k not in {"features","per_class_recall"}},indent=2))
if __name__=="__main__": main()
