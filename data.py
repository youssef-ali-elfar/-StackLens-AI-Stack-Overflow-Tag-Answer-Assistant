from pathlib import Path
from html.parser import HTMLParser
from zipfile import ZipFile
from contextlib import nullcontext
import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent

class Cleaner(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
    def handle_starttag(self, tag, attrs):
        if tag in ("p","pre","br","li","div"): self.parts.append("\n")
    def handle_endtag(self, tag):
        if tag in ("p","pre","li","div"): self.parts.append("\n")
    def handle_data(self, data):
        self.parts.append(data)

def clean(text):
    parser = Cleaner()
    parser.feed(str(text))
    return re.sub(r"\s+", " ", " ".join(parser.parts)).strip()

def answer_text(text):
    parser = Cleaner()
    parser.feed(str(text))
    return "".join(parser.parts).strip()

def load_data(path, limit=100000):
    path = Path(path)
    folder = path if path.is_dir() else path.parent
    local = all((folder / n).is_file() for n in ("Questions.csv", "Answers.csv", "Tags.csv"))
    with (nullcontext(None) if local else ZipFile(path)) as archive:
        def read(name, **kwargs):
            if local:
                return pd.read_csv(folder / name, encoding="latin1", **kwargs)
            matches = [n for n in archive.namelist() if n.rsplit("/",1)[-1].lower()==name.lower()]
            if len(matches)!=1:
                raise ValueError("Expected exactly one "+name)
            return pd.read_csv(archive.open(matches[0]), encoding="latin1", **kwargs)
        # Uniform deterministic priority sample across the full corpus.
        rng = np.random.default_rng(42)
        q = pd.DataFrame()
        for chunk in read("Questions.csv", usecols=["Id","Title","Body"], chunksize=25000):
            chunk["_priority"] = rng.random(len(chunk))
            q = pd.concat([q, chunk], ignore_index=True).nsmallest(limit, "_priority")
        q = q.sort_values("Id").drop(columns="_priority")
        ids = set(q.Id)
        tags = pd.concat([c[c.Id.isin(ids)] for c in read("Tags.csv", usecols=["Id","Tag"], chunksize=100000)])
        best = pd.DataFrame(columns=["Id","ParentId","Score","Body"])
        for c in read("Answers.csv", usecols=["Id","ParentId","Score","Body"], chunksize=50000):
            c = c[c.ParentId.isin(ids)]
            best = pd.concat([best,c]).sort_values(["Score","Id"],ascending=[False,True]).drop_duplicates("ParentId")
    q = q.merge(tags.dropna().groupby("Id").Tag.agg(list).rename("tags"), on="Id")
    q = q.merge(best.rename(columns={"Id":"answer_id","Body":"answer","Score":"answer_score"}),left_on="Id",right_on="ParentId")
    q["title"] = q.Title.map(clean)
    q["text"] = q.title+" "+q.Body.map(clean)
    q["key"] = q.text.str.lower().str.replace(r"\s+"," ",regex=True)
    q = q.drop_duplicates("key").reset_index(drop=True)
    train, remaining = train_test_split(q,test_size=.30,random_state=42)
    val,test = train_test_split(remaining,test_size=.5,random_state=42)
    top = train.tags.explode().value_counts().head(20).index.tolist()
    for d in (train,val,test):
        d["tags"] = d.tags.map(lambda a: sorted(set(a)&set(top)))
    return train,val,test,top
