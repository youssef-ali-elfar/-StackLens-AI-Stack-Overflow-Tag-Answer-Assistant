import joblib
import numpy as np
import pandas as pd
from data import ROOT,load_data
from precision_search import PrecisionSearch
from sklearn.preprocessing import normalize

def main(source=ROOT):
    train,val,_,labels=load_data(source/"data/stack.zip")
    _,m,h=joblib.load(source/"models/hybrid.joblib")
    _,tag=joblib.load(source/"models/best_tags.joblib")
    if list(m.train.Id)!=list(train.Id) or list(tag.train.Id)!=list(train.Id):
        raise ValueError("Model training split mismatch")
    s=PrecisionSearch(h)
    sample=val[val.tags.map(bool)].sample(n=min(200,int(val.tags.map(bool).sum())),random_state=42)
    records=[]
    for i,row in enumerate(sample.itertuples(),1):
        tags=tag.labels.inverse_transform(tag.predict([row.text])[0])[0]
        precision=s.search(row.title,row.text,tags)
        dense=normalize(h.vector(m.tokenizer(row.text)).reshape(1,-1))
        ds=(h.dense_index@dense.T).ravel()
        dense_only=[(m.train.iloc[j],float(ds[j])) for j in np.argsort(-ds)[:5] if ds[j]>0]
        for name,results in [("precision_experimental",precision),("dense_only",dense_only)]:
            hits=[bool(set(row.tags)&set(r.tags)) for r,s in results]
            records.append(dict(question_id=row.Id,method=name,hit5=int(any(hits)),precision5=sum(hits)/5,mrr=next((1/(j+1) for j,v in enumerate(hits) if v),0),returned=len(results)))
        if i%25==0: print(i,"/",len(sample),flush=True)
    out=ROOT/"results"
    out.mkdir(exist_ok=True)
    d=pd.DataFrame(records);d.to_csv(out/"new_retrieval_validation.csv",index=False)
    summary=d.groupby("method")[["hit5","precision5","mrr","returned"]].mean()
    summary.to_csv(out/"new_retrieval_validation_summary.csv")
    print(summary)
    print("Shared-tag proxy; dense-only comparison isolates representation relative to unfiltered cosine.")
if __name__=="__main__":
    import argparse
    from pathlib import Path
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",type=Path,default=ROOT)
    main(parser.parse_args().source)
