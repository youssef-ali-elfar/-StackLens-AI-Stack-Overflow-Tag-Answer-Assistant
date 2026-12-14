import re
from expanded_search import search,terms
from data import clean

def requirements(text):
    # Recognize calls, qualified names, underscore identifiers and CamelCase types.
    calls=re.findall(r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\s*(?=\()",text)
    qualified=re.findall(r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\b",text)
    types=re.findall(r"\b(?:[A-Z][a-z0-9]+){2,}\b|\b[a-z]+[A-Z][A-Za-z0-9]*\b|\b\w+_\w+\b",text)
    return sorted({x.strip().lower().rsplit(".",1)[-1] for x in calls+qualified+types})

def rank(path,title,text,tags=(),k=5):
    candidates=search(path,title,text,tags,k=100)
    required=requirements(text)
    detail=terms(text)-terms(title)-set(tags)
    words=terms(title)-set(tags)
    results=[]
    for row,base in candidates:
        a=clean(row["answer"])
        answer_tokens=set(re.findall(r"\b\w+\b",a.lower()))
        matched=[x for x in required if x in answer_tokens]
        coverage=len(matched)/len(required) if required else 0
        detail_overlap=len(detail&terms(a))/max(len(detail),1)
        title_overlap=len(words&terms(a+" "+row["title"]))/max(len(words),1)
        if required:
            score=.45*base+.40*coverage+.10*detail_overlap+.05*title_overlap
        else:
            score=.75*base+.15*detail_overlap+.10*title_overlap
        enriched=dict(row,matched_requirements=matched,requested_requirements=required)
        results.append((enriched,float(score)))
    return sorted(results,key=lambda x:-x[1])[:k]
