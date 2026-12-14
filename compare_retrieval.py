from pathlib import Path
import numpy as np
import pandas as pd
from data import ROOT, load_data
from engine import Engine
from hybrid import HybridSearch

def evaluate():
    train, val, _, labels = load_data(ROOT / "data/stack.zip")
    model = Engine(train, labels)
    hybrid = HybridSearch(model)
    rows = []
    for row in val.itertuples():
        relevant = set(row.tags)
        if not relevant:
            continue
        methods = {
            "cosine": model.retrieve(row.text),
            "tag_aware": model.retrieve(row.text,tag_aware=True),
            "hybrid": hybrid.search(row.title,row.text,use_bm25=False),
            "bm25_hybrid": hybrid.search(row.title,row.text,use_bm25=True)
        }
        for method, results in methods.items():
            hits = [bool(relevant.intersection(r.tags)) for r,s in results]
            rows.append({"question_id":row.Id,"method":method,"hit5":int(any(hits)),
                         "precision5":sum(hits)/5,"mrr":next((1/(i+1) for i,h in enumerate(hits) if h),0),
                         "returned":len(results)})
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(out/"retrieval_validation.csv",index=False)
    summary = result.groupby("method")[["hit5","precision5","mrr","returned"]].mean()
    summary.to_csv(out/"retrieval_validation_summary.csv")
    print(summary)
    print("Relevance proxy: shared tags; actual answer correctness requires human review.")
if __name__ == "__main__":
    evaluate()
