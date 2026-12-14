import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import normalize
from gensim.models import Word2Vec

class HybridSearch:
    def __init__(self, engine):
        self.engine = engine
        self.title_vectorizer = TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, stop_words="english")
        self.title_index = self.title_vectorizer.fit_transform(engine.train.title)
        self.bm_vectorizer = CountVectorizer(stop_words="english", ngram_range=(1,2), max_features=100000)
        counts = self.bm_vectorizer.fit_transform(engine.train.title)
        lengths = np.asarray(counts.sum(axis=1)).ravel()
        df = np.asarray((counts > 0).sum(axis=0)).ravel()
        idf = np.log1p((len(lengths)-df+.5)/(df+.5))
        bm = counts.astype(np.float32).tocsr()
        row_ids = np.repeat(np.arange(bm.shape[0]), np.diff(bm.indptr))
        denom = bm.data + 1.5*(.25+.75*lengths[row_ids]/max(lengths.mean(),1))
        bm.data = (bm.data*2.5/denom*idf[bm.indices]).astype(np.float32)
        self.bm_index = bm
        tokens = engine.tokenizer
        corpus = [tokens(t) for t in engine.train.text]
        self.embedding = Word2Vec(corpus, vector_size=100, min_count=2, workers=1, seed=42, epochs=10)
        self.dense_index = normalize(np.stack([self.vector(t) for t in corpus]))
    def vector(self, tokens):
        terms = [t for t in tokens if t in self.embedding.wv]
        return np.mean([self.embedding.wv[t] for t in terms], axis=0) if terms else np.zeros(100)
    def search(self, title, text, k=5, tag_aware=True, use_bm25=True):
        e = self.engine
        title_scores = (self.title_index @ self.title_vectorizer.transform([title]).T).toarray().ravel()
        full_scores = (e.index @ normalize(e.transform([text])).T).toarray().ravel()
        dense = normalize(self.vector(e.tokenizer(text)).reshape(1,-1))
        dense_scores = np.maximum(0, (self.dense_index @ dense.T).ravel())
        # Initial weights; select on validation before treating as optimal.
        scores = .65*title_scores + .25*full_scores + .10*dense_scores
        if use_bm25:
            q = self.bm_vectorizer.transform([title])
            q.data[:] = 1
            bm = (self.bm_index @ q.T).toarray().ravel()
            # Per-query scaling, not a probability.
            bm = bm / max(float(bm.max()), 1.0)
            scores = .55*bm + .25*title_scores + .10*full_scores + .10*dense_scores
        pred = set(e.labels.inverse_transform(e.predict([text])[0])[0])
        allowed = np.ones(len(scores), dtype=bool)
        if tag_aware and pred:
            allowed = np.array([bool(pred.intersection(tags)) for tags in e.train.tags])
        # Require lexical evidence; semantic similarity alone can be generic.
        allowed &= (title_scores >= .08) & (scores >= .12)
        indices = [i for i in np.argsort(-scores,kind="stable") if allowed[i]][:k]
        return [(e.train.iloc[i],float(scores[i])) for i in indices]
