from pathlib import Path
import argparse
import joblib
import pandas as pd
from data import ROOT,load_data
from expanded_search import search
from smart_rerank import rank

def main(source):
    train,val,_,labels=load_data(source/"data/stack.zip")
    _,tag=joblib.load(source/"models/best_tags.joblib")
    if list(tag.train.Id)!=list(train.Id) or list(tag.labels.classes_)!=labels:
        raise ValueError("Classifier split mismatch")
    sample=val[val.tags.map(bool)].sample(n=min(200,int(val.tags.map(bool).sum())),random_state=42)
    old=pd.read_csv(source/"results/retrieval_validation.csv")
    assert set(sample.Id)==set(old.question_id), "Validation query IDs differ"
    predicted=tag.labels.inverse_transform(tag.predict(sample.text)[0])
    rows=[]
    for i,(q,tags) in enumerate(zip(sample.itertuples(),predicted),1):
        for name,method in [("expanded_corpus",search),("smart_reranking",rank)]:
            hits=[bool(set(q.tags)&set(r["tags"])) for r,s in method(source/"models/expanded.sqlite",q.title,q.text,tags)]
            rows.append(dict(question_id=q.Id,method=name,hit5=int(any(hits)),precision5=sum(hits)/5,mrr=next((1/(j+1) for j,x in enumerate(hits) if x),0),returned=len(hits)))
        if i%25==0: print(i,"/ 200",flush=True)
    out=ROOT/"results"
    out.mkdir(exist_ok=True)
    result=pd.DataFrame(rows)
    result.to_csv(out/"expanded_validation.csv",index=False)
    summary=result.groupby("method")[["hit5","precision5","mrr","returned"]].mean()
    summary.to_csv(out/"expanded_validation_summary.csv")
    print(summary)
    print("Shared-tag proxy; expanded corpus differs from original training index.")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=ROOT)
    main(p.parse_args().source)
