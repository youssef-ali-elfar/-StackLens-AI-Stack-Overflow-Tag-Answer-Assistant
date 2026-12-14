import argparse
import hashlib
import re
import sqlite3
from contextlib import closing
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from data import ROOT,clean,load_data

def build(source, destination, limit=250000):
    folder=source/"data"
    _,val,test,_=load_data(folder/"stack.zip")
    protected=pd.concat([val,test])
    held_ids=set(protected.Id)
    held_keys=set(protected.key)
    rng=np.random.default_rng(42)
    sampled=pd.DataFrame()
    for chunk in pd.read_csv(folder/"Questions.csv",usecols=["Id","Title","Body"],encoding="latin1",chunksize=25000):
        chunk["_priority"]=rng.random(len(chunk))
        chunk=chunk[~chunk.Id.isin(held_ids)]
        sampled=pd.concat([sampled,chunk],ignore_index=True).nsmallest(limit,"_priority")
    print("Questions sampled:",len(sampled),flush=True)
    sampled["title"]=sampled.Title.map(clean)
    sampled["text"]=sampled.title+" "+sampled.Body.map(clean)
    sampled["key"]=sampled.text.str.lower().str.replace(r"\s+"," ",regex=True)
    sampled=sampled[~sampled.key.isin(held_keys)].drop_duplicates("key")
    ids=set(sampled.Id)
    tags=pd.concat([c[c.Id.isin(ids)] for c in pd.read_csv(folder/"Tags.csv",usecols=["Id","Tag"],encoding="latin1",chunksize=100000)])
    best={}
    for n,c in enumerate(pd.read_csv(folder/"Answers.csv",usecols=["Id","ParentId","Score","Body"],encoding="latin1",chunksize=50000),1):
        for r in c[c.ParentId.isin(ids)].itertuples():
            old=best.get(r.ParentId)
            if old is None or (r.Score,-r.Id)>(old[0],-old[1]):
                best[r.ParentId]=(r.Score,r.Id,r.Body)
        if n%20==0: print("Answer chunks scanned:",n,flush=True)
    tagmap=tags.dropna().groupby("Id").Tag.agg(list).to_dict()
    destination.parent.mkdir(exist_ok=True)
    tmp=destination.with_suffix(".building")
    if tmp.exists(): tmp.unlink()
    with closing(sqlite3.connect(tmp)) as db, db:
        db.execute("CREATE TABLE posts(id INTEGER PRIMARY KEY,title TEXT,body TEXT,answer TEXT,answer_id INTEGER,votes INTEGER,tags TEXT)")
        db.execute("CREATE VIRTUAL TABLE search USING fts5(title,body,answer,content='',tokenize='unicode61')")
        import json
        batch=[]; index=[]
        for r in sampled.itertuples():
            if r.Id not in best: continue
            score,aid,answer=best[r.Id]
            batch.append((int(r.Id),r.title,r.text,str(answer),int(aid),int(score),json.dumps(tagmap.get(r.Id,[]))))
            index.append((int(r.Id),r.title,r.text,clean(answer)))
            if len(batch)>=1000:
                db.executemany("INSERT INTO posts VALUES(?,?,?,?,?,?,?)",batch)
                db.executemany("INSERT INTO search(rowid,title,body,answer) VALUES(?,?,?,?)",index)
                batch.clear();index.clear()
        if batch:
            db.executemany("INSERT INTO posts VALUES(?,?,?,?,?,?,?)",batch)
            db.executemany("INSERT INTO search(rowid,title,body,answer) VALUES(?,?,?,?)",index)
        db.execute("CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT)")
        db.execute("INSERT INTO meta VALUES('version','expanded-v1')")
        count=db.execute("SELECT count(*) FROM posts").fetchone()[0]
        print("Indexed",count,"questions",flush=True)
    tmp.replace(destination)

def terms(text):
    return set(re.findall(r"(?u)\b\w+\b",text.lower()))-ENGLISH_STOP_WORDS

def search(path,title,text,tags=(),k=5):
    import json
    title_terms=terms(title)
    if not title_terms: return []
    # Technical identifiers with punctuation are matched as phrases, not regex guesses.
    api=set(re.findall(r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+|\b[A-Za-z_]\w*(?=\s*\()",text))
    tokens=sorted(title_terms|{w.lower() for name in api for w in re.findall(r"\w+",name)})[:40]
    query=" OR ".join('"'+t.replace('"','""')+'"' for t in tokens)
    with closing(sqlite3.connect(path)) as db:
        rows=db.execute("SELECT p.*,bm25(search,5.0,1.0,2.0) AS rank FROM search JOIN posts p ON p.id=search.rowid WHERE search MATCH ? ORDER BY rank LIMIT 600",(query,)).fetchall()
    languages={"python","java","javascript","c#","c++","php","objective-c","ruby","swift","typescript","c"}
    explicit={t for t in languages if re.search(r"(?<![\w+#-])"+re.escape(t)+r"(?![\w+#-])",title.lower())}
    best_rank=max([-r[7] for r in rows],default=1) or 1
    result=[]
    for id,title2,body,answer,aid,votes,rawtags,bm in rows:
        actual=set(json.loads(rawtags))
        if explicit and not explicit&actual: continue
        a=clean(answer)
        title_match=len(title_terms&terms(title2))/len(title_terms)
        answer_match=len(title_terms&terms(a))/len(title_terms)
        api_match=sum(x.lower().rstrip("()") in a.lower() for x in api)/max(len(api),1)
        if title_match<.25 and answer_match<.5: continue
        tag_match=len(set(tags)&actual)/max(len(tags),1)
        score=.28*(-bm/best_rank)+.27*title_match+.18*answer_match+.20*api_match+.04*min(np.log1p(max(votes,0))/5,1)+.03*tag_match
        result.append((float(score),dict(title=title2,answer=answer,tags=sorted(actual),votes=int(votes),id=int(id),answerId=int(aid))))
    result.sort(key=lambda x:-x[0])
    return [(r,s) for s,r in result[:k]]

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",type=Path,default=ROOT)
    parser.add_argument("--output",type=Path,default=ROOT/"models/expanded.sqlite")
    parser.add_argument("--limit",type=int,default=250000)
    args=parser.parse_args()
    build(args.source,args.output,args.limit)
