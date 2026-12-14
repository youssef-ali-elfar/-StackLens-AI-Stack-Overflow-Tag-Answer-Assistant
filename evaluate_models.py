import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import f1_score, classification_report, multilabel_confusion_matrix
from data import ROOT, load_data
from engine import Engine
from hybrid import HybridSearch

def main(root, queries):
    train,val,_,labels=load_data(root/"data/stack.zip")
    out=ROOT/"results"
    out.mkdir(exist_ok=True)
    print("Split:",len(train),len(val),flush=True)
    _,m,h=joblib.load(root/"models/hybrid.joblib")
    if list(m.train.Id)!=list(train.Id) or list(m.labels.classes_)!=labels:
        raise ValueError("Saved model does not match current data split; restart web.py first.")
    y=m.labels.transform(val.tags)
    pred,scores=m.predict(val.text)
    baseline=np.tile([int(t in labels[:5]) for t in labels],(len(val),1))
    rows=[]
    for name,p in [("frequent_tags",baseline),("tfidf_svm",pred)]:
        rows.append({"method":name,"micro_f1":f1_score(y,p,average="micro",zero_division=0),"macro_f1":f1_score(y,p,average="macro",zero_division=0)})
    pd.DataFrame(rows).to_csv(out/"classification_initial.csv",index=False)
    pd.DataFrame(classification_report(y,pred,target_names=labels,output_dict=True,zero_division=0)).T.to_csv(out/"per_tag.csv")
    cm=multilabel_confusion_matrix(y,pred)
    pd.DataFrame(cm.reshape(-1,4),index=labels,columns=["TN","FP","FN","TP"]).to_csv(out/"confusion_by_tag.csv")
    errors=val.loc[np.any(y!=pred,axis=1),["Id","title","tags"]].copy()
    errors["predicted"]=list(m.labels.inverse_transform(pred[np.any(y!=pred,axis=1)]))
    errors.to_csv(out/"classification_errors.csv",index=False)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
    sample=val[val.tags.map(bool)].sample(n=min(queries,int(val.tags.map(bool).sum())),random_state=42)
    records=[]; review=[]
    for j,row in enumerate(sample.itertuples()):
        relevant=set(row.tags)
        methods={"cosine":m.retrieve(row.text),"tag_aware":m.retrieve(row.text,tag_aware=True),"hybrid":h.search(row.title,row.text,use_bm25=False),"bm25_hybrid":h.search(row.title,row.text,use_bm25=True)}
        for method,results in methods.items():
            hits=[bool(relevant.intersection(r.tags)) for r,s in results]
            records.append({"question_id":row.Id,"method":method,"hit5":int(any(hits)),"precision5":sum(hits)/5,"mrr":next((1/(i+1) for i,x in enumerate(hits) if x),0),"returned":len(results)})
            if j<30:
                for rank,(r,s) in enumerate(results,1):
                    review.append({"question_id":row.Id,"query":row.title,"method":method,"rank":rank,"retrieved_id":r.Id,"retrieved_title":r.title,"score":s,"human_relevant":"","answer_correct":""})
        if (j+1)%25==0: print("Retrieval",j+1,"/",len(sample),flush=True)
    result=pd.DataFrame(records)
    result.to_csv(out/"retrieval_validation.csv",index=False)
    summary=result.groupby("method")[["hit5","precision5","mrr","returned"]].mean()
    summary.to_csv(out/"retrieval_validation_summary.csv")
    pd.DataFrame(review).to_csv(out/"human_review.csv",index=False)
    print(summary.to_string(),flush=True)
    print("Shared-tag relevance proxy only; complete human review separately.",flush=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ax=summary[["hit5","precision5","mrr"]].plot.bar(figsize=(10,5),ylim=(0,1),rot=15)
    ax.set_ylabel("Score"); ax.set_title("Validation retrieval: shared-tag proxy")
    ax.figure.tight_layout(); ax.figure.savefig(out/"retrieval_comparison.png",dpi=150)
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--queries",type=int,default=200)
    args=parser.parse_args()
    main(args.root,args.queries)

