from data import ROOT,load_data
from engine import Engine
from sklearn.metrics import f1_score,classification_report, multilabel_confusion_matrix
import numpy as np
import pandas as pd
import warnings
from sklearn.exceptions import ConvergenceWarning
import shutil

def run(final=False):
    train,val,test,labels=load_data(ROOT/"data/stack.zip")
    out=ROOT/"results"
    out.mkdir(exist_ok=True)
    target=test if final else val
    split="test" if final else "validation"
    configs=[("tfidf","svm","text",(1,2),None,1),("tfidf","lr","text",(1,2),None,1),("bow","svm","text",(1,2),None,1),("dense","svm","text",(1,2),None,1),("tfidf","svm","title",(1,2),None,1),("tfidf","svm","text",(1,1),None,1),("tfidf","svm","text",(1,2),"english",1),("tfidf","svm","text",(1,2),None,.1)]
    config_ids=list(range(len(configs)))
    if final:
        previous=pd.read_csv(out/"validation.csv")
        if len(previous.drop_duplicates(["config","seed"])) != 24:
            raise ValueError("Complete all 24 validation runs before final evaluation.")
        if "converged" in previous and not previous.converged.fillna(False).all():
            raise ValueError("Resolve convergence warnings before final evaluation.")
        best=int(previous.groupby("config").macro_f1.mean().idxmax())
        configs=[configs[best]]
        config_ids=[best]
    checkpoint=out/f"{split}.csv"
    records=[]
    if checkpoint.exists():
        previous=pd.read_csv(checkpoint)
        if "converged" not in previous.columns:
            backup=out/f"{split}_before_resume.csv"
            if not backup.exists(): shutil.copy2(checkpoint,backup)
            # Existing TF-IDF runs are stable; old BoW runs reported warnings.
            previous=previous[previous.config.isin([0,1])].copy() if not final else previous.iloc[0:0].copy()
            previous["converged"]=True
        records=previous[previous.config.isin(config_ids) & previous.converged.eq(True)].drop_duplicates(["config","seed"],keep="last").to_dict("records")
    completed={(int(r["config"]),int(r["seed"])) for r in records}
    total=len(config_ids)*3
    print(f"Resuming {len(completed)}/{total} completed runs",flush=True)
    y0 = np.array([[int(t in row) for t in labels] for row in target.tags])
    most = train.tags.explode().value_counts().head(5).index
    baseline = np.tile([int(t in most) for t in labels],(len(target),1))
    pd.DataFrame([{"micro_f1":f1_score(y0,baseline,average="micro",zero_division=0),"macro_f1":f1_score(y0,baseline,average="macro",zero_division=0)}]).to_csv(out/f"{split}_baseline.csv",index=False)
    for i,config in zip(config_ids,configs):
        for seed in (42,123,2026):
            if (i,seed) in completed:
                print(f"Skip config {i}, seed {seed}",flush=True)
                continue
            rep,clf,field,ngram,stop,c=config
            print(f"Run {len(completed)+1}/{total}: config {i}, {rep}/{clf}, seed {seed}",flush=True)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always",ConvergenceWarning)
                m=Engine(train,labels,rep,clf,field,seed,ngram,stop,c)
            converged=not any(issubclass(w.category,ConvergenceWarning) for w in caught)
            if not converged: print("Convergence warning: result recorded but requires review.",flush=True)
            y=m.labels.transform(target.tags)
            pred,scores=m.predict(target[field])
            p5=np.mean([row[np.argsort(-score)[:5]].sum()/5 for row,score in zip(y,scores)])
            records.append(dict(config=i,representation=rep,classifier=clf,field=field,ngram=str(ngram),stop=stop,C=c,seed=seed,micro_f1=f1_score(y,pred,average="micro",zero_division=0),macro_f1=f1_score(y,pred,average="macro",zero_division=0),precision5=p5,converged=converged))
            temp=checkpoint.with_suffix(".tmp")
            pd.DataFrame(records).to_csv(temp,index=False)
            temp.replace(checkpoint)
            completed.add((i,seed))
            print(f"Saved {len(completed)}/{total}",flush=True)
            if seed==42:
                pd.DataFrame(classification_report(y,pred,target_names=labels,output_dict=True,zero_division=0)).T.to_csv(out/f"{split}_{i}_per_tag.csv")
                cm=multilabel_confusion_matrix(y,pred)
                pd.DataFrame(cm.reshape(-1,4),index=labels,columns=["TN","FP","FN","TP"]).to_csv(out/f"{split}_{i}_confusion.csv")
                errors=target.copy()
                errors["prediction"]=list(m.labels.inverse_transform(pred))
                errors=errors[np.any(y!=pred,axis=1)]
                errors[["Id","title","tags","prediction"]].to_csv(out/f"{split}_{i}_errors.csv",index=False)
            if rep=="dense":
                word=m.embedding.wv.index_to_key[0]
                print(word,m.embedding.wv.most_similar(word))
    print(pd.DataFrame(records).groupby("config")[["micro_f1","macro_f1","precision5"]].agg(["mean","std"]))
if __name__=="__main__":
    import sys
    run("--final" in sys.argv)
