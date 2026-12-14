import re
import numpy as np
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from data import clean

class PrecisionSearch:
    def __init__(self, hybrid):
        self.h = hybrid
        self.e = hybrid.engine
        self.analyze = hybrid.title_vectorizer.build_analyzer()
    def search(self, title, text, tags=(), k=5):
        h,e = self.h,self.e
        terms = set(re.findall(r"(?u)\b\w+\b",title.lower())) - ENGLISH_STOP_WORDS - set(tags)
        if not terms:
            return []
        phrases = {t for t in self.analyze(title) if " " in t}
        q = h.title_vectorizer.transform([title])
        lexical = (h.title_index @ q.T).toarray().ravel()
        full = (e.index @ normalize(e.transform([text])).T).toarray().ravel()
        bq = h.bm_vectorizer.transform([title]); bq.data[:] = 1
        bm = (h.bm_index @ bq.T).toarray().ravel()
        bm = bm/max(float(bm.max()),1.)
        # Expansion is corpus-based and restricted to meaningful vocabulary.
        expansion = []
        for term in sorted(terms, key=lambda t: h.title_vectorizer.vocabulary_.get(t,10**9))[:6]:
            if term in h.embedding.wv:
                expansion.extend(w for w,s in h.embedding.wv.most_similar(term,topn=3)
                                 if s>=.60 and w not in ENGLISH_STOP_WORDS and w not in terms)
        expanded = h.title_vectorizer.transform([" ".join([title]+expansion)])
        exp = (h.title_index @ expanded.T).toarray().ravel()
        rank = .45*bm+.35*lexical+.15*full+.05*exp
        if tags:
            eligible = np.array([bool(set(tags).intersection(t)) for t in e.train.tags])
        else:
            eligible = np.ones(len(rank),dtype=bool)
        languages = {"python","java","javascript","c#","c++","php","objective-c","ruby","swift","typescript","c"}
        explicit = {tag for tag in set(tags)&languages
                    if re.search(r"(?<![\w+#-])"+re.escape(tag)+r"(?![\w+#-])",title.lower())}
        if explicit:
            eligible &= np.array([bool(explicit.intersection(t)) for t in e.train.tags])
        candidates = [i for i in np.argsort(-rank,kind="stable") if eligible[i] and lexical[i]>0][:250]
        if not candidates:
            return []
        rows = e.train.iloc[candidates]
        answers = e.transform([clean(a) for a in rows.answer])
        answer_sim = (normalize(answers) @ normalize(e.transform([text])).T).toarray().ravel()
        scored=[]
        for pos,(i,row) in enumerate(zip(candidates,rows.itertuples())):
            title_terms = set(re.findall(r"(?u)\b\w+\b",row.title.lower()))
            answer_terms = set(re.findall(r"(?u)\b\w+\b",clean(row.answer).lower()))
            coverage = len(terms & (title_terms|answer_terms))/len(terms)
            title_phrase = len(phrases.intersection(self.analyze(row.title)))/max(len(phrases),1)
            # Conservative evidence gate: return fewer matches rather than padding.
            if coverage < .50 or (len(terms)>=3 and len(terms&title_terms)<2):
                continue
            score = .35*rank[i]+.25*coverage+.20*title_phrase+.20*answer_sim[pos]
            if score >= .30:
                scored.append((i,float(score)))
        scored.sort(key=lambda pair:-pair[1])
        return [(e.train.iloc[i],s) for i,s in scored[:k]]
