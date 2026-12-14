import csv
from html.parser import HTMLParser
from pathlib import Path
import pandas as pd

class AnswerParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks=[]
        self.buffer=[]
        self.code=False
    def flush(self):
        value="".join(self.buffer).strip()
        if value:
            self.blocks.append({"kind":"code" if self.code else "text","text":value})
        self.buffer=[]
    def handle_starttag(self,tag,attrs):
        if tag=="pre":
            self.flush()
            self.code=True
        elif tag in ("p","br","li","div"):
            self.buffer.append("\n")
    def handle_endtag(self,tag):
        if tag=="pre":
            self.flush()
            self.code=False
        elif tag in ("p","li","div"):
            self.buffer.append("\n")
    def handle_data(self,value):
        self.buffer.append(value)

def answer_blocks(html):
    parser=AnswerParser()
    parser.feed(str(html))
    parser.flush()
    return parser.blocks

def metrics(root):
    folder=Path(root)/"results"
    def read(name):
        path=folder/name
        if not path.exists(): return []
        return pd.read_csv(path).fillna("").to_dict("records")
    v=pd.DataFrame(read("validation.csv"))
    configurations=[]
    if not v.empty:
        for config,group in v.groupby("config"):
            configurations.append({"config":int(config),"runs":len(group),
                **{k:float(group[k].mean()) for k in ("micro_f1","macro_f1","precision5")},
                **{k+"_std":float(group[k].std()) if len(group)>1 else None for k in ("micro_f1","macro_f1","precision5")}})
    return {"validation":configurations,"test":read("test.csv"),
      "retrieval":read("retrieval_validation_summary.csv")+read("new_retrieval_validation_summary.csv")+read("expanded_validation_summary.csv"),
      "errors":read("error_type_counts.csv"),"per_tag":read("test_6_per_tag.csv")}
