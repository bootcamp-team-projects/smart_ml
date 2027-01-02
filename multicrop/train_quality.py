"""Train separate crop models from consented labeled specimen images."""
import csv, json, hashlib, argparse
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from .quality import decode, features, fingerprint, LABELS
from .farm import CROPS

def train(manifest, output, source_kind):
    root=Path(manifest).resolve().parent
    datasets={c:[] for c in CROPS}
    seen={}
    with open(manifest,encoding="utf-8",newline="") as f:
        for row in csv.DictReader(f):
            crop,label,group=row["crop"],row["label"],row["group_id"]
            if crop not in CROPS or label not in LABELS or not group.strip(): raise ValueError("invalid manifest")
            path=(root/row["path"]).resolve()
            if not path.is_relative_to(root): raise ValueError("path traversal")
            data=path.read_bytes()
            img=decode(data); digest=hashlib.sha256(data).hexdigest(); fp=fingerprint(img)
            if digest in seen or (crop,fp) in seen: raise ValueError("duplicate image or perceptual fingerprint")
            seen[digest]=True; seen[crop,fp]=True
            datasets[crop].append((features(img),LABELS.index(label),group))
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    report={}
    for crop,rows in datasets.items():
        if len(rows)<30 or any(len({r[2] for r in rows if r[1]==k})<10 for k in (0,1)):
            report[crop]={"status":"insufficient_labeled_groups","images":len(rows)}; continue
        X=np.array([r[0] for r in rows]); y=np.array([r[1] for r in rows]); groups=np.array([r[2] for r in rows])
        splitter=StratifiedGroupKFold(5,shuffle=True,random_state=42)
        trainval,test=next(splitter.split(X,y,groups))
        tr,va=next(StratifiedGroupKFold(4,shuffle=True,random_state=43).split(X[trainval],y[trainval],groups[trainval]))
        train_idx,val=trainval[tr],trainval[va]
        if any(len(set(y[idx]))!=2 for idx in (train_idx,val,test)):
            report[crop]={"status":"invalid_group_split","images":len(rows)}; continue
        scaler=StandardScaler().fit(X[train_idx]); clf=LogisticRegression(max_iter=1000,class_weight="balanced",random_state=42).fit(scaler.transform(X[train_idx]),y[train_idx])
        pv=clf.predict_proba(scaler.transform(X[val])); threshold=.8
        for t in (.8,.85,.9,.95):
            keep=pv.max(axis=1)>=t
            if keep.sum()>=5 and (pv.argmax(axis=1)[keep]==y[val][keep]).mean()>=.8: threshold=t; break
        pt=clf.predict_proba(scaler.transform(X[test])); pred=pt.argmax(axis=1)
        precision,recall,f1,_=precision_recall_fscore_support(y[test],pred,labels=[0,1],zero_division=0)
        keep=pt.max(axis=1)>=threshold
        accepted=float((pred[keep]==y[test][keep]).mean()) if keep.any() else None
        qualified=bool(source_kind=="real_labeled_images" and f1.mean()>=.7 and min(recall)>=.6 and keep.sum()>=5 and accepted>=.8)
        report[crop]={"status":"qualified" if qualified else "not_qualified","images":len(rows),"train":len(train_idx),"validation":len(val),"test":len(test),"macro_f1":round(float(f1.mean()),4),"recall":recall.tolist(),"precision":precision.tolist(),"confusion_matrix":confusion_matrix(y[test],pred,labels=[0,1]).tolist(),"coverage":round(float(keep.mean()),4),"accepted_accuracy":accepted,"source_kind":source_kind}
        model={"crop":crop,"qualified":qualified,"source_kind":source_kind,"mean":scaler.mean_.tolist(),"scale":scaler.scale_.tolist(),"coef":clf.coef_[0].tolist(),"intercept":float(clf.intercept_[0]),"threshold":threshold}
        (output/(crop+".json")).write_text(json.dumps(model),encoding="utf-8")
    (output/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("manifest"); p.add_argument("output"); p.add_argument("--source-kind",required=True,choices=["synthetic_fixture","real_labeled_images"]); args=p.parse_args()
    print(json.dumps(train(args.manifest,args.output,args.source_kind),indent=2))
