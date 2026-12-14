import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from data import clean

class Engine:
    def __init__(self, train, labels, representation="tfidf", classifier="svm", field="text", seed=42, ngram=(1,2), stop=None, c=1):
        self.train = train.reset_index(drop=True)
        self.labels = MultiLabelBinarizer(classes=labels).fit(train.tags)
        self.field = field
        self.tokenizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b").build_analyzer()
        self.representation = representation
        if representation == "dense":
            from gensim.models import Word2Vec
            self.embedding = Word2Vec([self.tokenizer(t) for t in train[field]],vector_size=100,min_count=2,workers=1,seed=seed,epochs=10)
            self.matrix = self.transform(train[field])
        else:
            cls = TfidfVectorizer if representation=="tfidf" else CountVectorizer
            self.vectorizer = cls(ngram_range=ngram,max_features=40000,stop_words=stop,token_pattern=r"(?u)\b\w+\b")
            self.matrix = self.vectorizer.fit_transform(train[field])
            if representation == "bow":
                from sklearn.preprocessing import normalize
                self.matrix = normalize(self.matrix)
        base = LinearSVC(C=c,random_state=seed,dual="auto",max_iter=10000) if classifier=="svm" else LogisticRegression(C=c,max_iter=500,random_state=seed)
        self.model = OneVsRestClassifier(base).fit(self.matrix,self.labels.transform(train.tags))
        from sklearn.preprocessing import normalize
        self.index = normalize(self.matrix)
    def transform(self, texts):
        if self.representation!="dense":
            matrix = self.vectorizer.transform(texts)
            if self.representation == "bow":
                from sklearn.preprocessing import normalize
                matrix = normalize(matrix)
            return matrix
        rows=[]
        for text in texts:
            v=[self.embedding.wv[t] for t in self.tokenizer(text) if t in self.embedding.wv]
            rows.append(np.mean(v,axis=0) if v else np.zeros(100))
        return np.stack(rows)
    def predict(self, texts):
        scores=self.model.decision_function(self.transform(texts))
        if scores.ndim==1: scores=scores.reshape(-1,1)
        result=np.zeros_like(scores,dtype=int)
        for i,row in enumerate(scores):
            idx=np.argsort(-row)[:5]
            result[i,idx[row[idx]>0]]=1
        return result,scores
    def retrieve(self,text,k=5,tag_aware=False):
        from sklearn.preprocessing import normalize
        query=normalize(self.transform([text]))
        scores=self.index @ query.T
        if hasattr(scores,"toarray"): scores=scores.toarray()
        scores=np.asarray(scores).ravel()
        order = np.argsort(-scores, kind="stable")
        if tag_aware:
            predicted = set(self.labels.inverse_transform(self.predict([text])[0])[0])
            if predicted:
                overlap = np.array([len(predicted.intersection(tags)) for tags in self.train.tags])
                # Prioritize matching tags, then cosine similarity.
                order = np.lexsort((-scores, -overlap))
                order = [i for i in order if overlap[i] > 0]
        return [(self.train.iloc[i],float(scores[i])) for i in order if scores[i]>0][:k]

