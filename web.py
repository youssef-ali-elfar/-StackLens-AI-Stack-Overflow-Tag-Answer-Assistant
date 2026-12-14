from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from threading import Thread
import json
import sqlite3
from contextlib import closing
from data import ROOT, load_data, clean, answer_text
from engine import Engine
from hybrid import HybridSearch
import joblib
import sklearn, gensim, hashlib, os
from deploy import load_tag_model
from precision_search import PrecisionSearch
from dashboard import metrics,answer_blocks
from expanded_search import search as expanded_search
from smart_rerank import rank as smart_search

state = {"status": "Preparing dataset...", "model": None}
def prepare():
    try:
        folder = ROOT / "data"
        paths = [folder / n for n in ("Questions.csv","Answers.csv","Tags.csv")]
        if not all(f.exists() for f in paths):
            paths = [folder / "stack.zip"]
        signature = hashlib.sha256(repr(("hybrid-bm25-v2", sklearn.__version__, gensim.__version__, [(f.name,f.stat().st_size,f.stat().st_mtime_ns) for f in paths], [(n, (ROOT/n).read_bytes()) for n in ("data.py","engine.py","hybrid.py")])).encode()).hexdigest()
        cache = ROOT / "models" / "hybrid.joblib"
        cache.parent.mkdir(exist_ok=True)
        cached = None
        if cache.exists():
            state["status"] = "Loading saved local model..."
            try:
                cached = joblib.load(cache)
            except Exception:
                cached = None
        if cached and cached[0] == signature:
            _, model, hybrid = cached
        else:
            train, val, test, labels = load_data(folder / "stack.zip")
            state["status"] = "Training tag classifier..."
            model = Engine(train, labels)
            state["status"] = "Training Word2Vec and title index..."
            hybrid = HybridSearch(model)
            state["status"] = "Saving local models..."
            tmp = cache.with_suffix(".tmp")
            joblib.dump((signature, model, hybrid), tmp, compress=3)
            os.replace(tmp,cache)
        state["status"] = "Preparing best validated tag classifier..."
        state["tag_model"] = load_tag_model(model, ROOT / "results/validation.csv", ROOT / "models", signature)
        state["precision_search"] = PrecisionSearch(hybrid)
        index=ROOT/"models/expanded.sqlite"
        state["expanded_count"]=0
        if index.exists():
            with closing(sqlite3.connect(index.as_uri()+"?mode=ro",uri=True)) as db:
                state["expanded_count"]=db.execute("SELECT count(*) FROM posts").fetchone()[0]
        state["hybrid"] = hybrid
        state["model"] = model
        state["status"] = "Ready"
    except Exception as exc:
        state["status"] = "Error: " + str(exc)

class Handler(BaseHTTPRequestHandler):
    def send_json(self, body, status=200):
        payload = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)
    def do_GET(self):
        if self.path == "/api/status":
            m = state["model"]
            self.send_json({"status": state["status"], "ready": m is not None, "questions": len(m.train) if m else 0, "expanded_questions": state.get("expanded_count",0), "tags": list(m.labels.classes_) if m else []})
        elif self.path == "/api/metrics":
            self.send_json(metrics(ROOT))
        elif self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write((ROOT / "web.html").read_bytes())
        else:
            self.send_error(404)
    def do_POST(self):
        if self.path != "/api/search":
            self.send_error(404)
            return
        try:
            n = int(self.headers["Content-Length"])
            if not 0 < n <= 100000:
                raise ValueError("Invalid request size")
            body = json.loads(self.rfile.read(n))
            q = clean(str(body.get("title", "")) + " " + str(body.get("body", "")))
            if not q:
                raise ValueError("Enter a question")
            m = state["model"]
            if m is None:
                self.send_json({"error": state["status"]}, 503)
                return
            tag_model = state["tag_model"]
            pred, _ = tag_model.predict([q])
            selected = body.get("mode", "hybrid")
            if selected in ("expanded","smart"):
                index=ROOT/"models/expanded.sqlite"
                if not index.exists():
                    self.send_json({"error":"Build the expanded index once with python expanded_search.py"},400)
                    return
                matches=[]
                searcher = smart_search if selected=="smart" else expanded_search
                for row,score in searcher(index,clean(body.get("title","")),q,tag_model.labels.inverse_transform(pred)[0] if body.get("tagAware",True) else ()):
                    raw=row["answer"]
                    row["answer"]=answer_text(raw)
                    row["blocks"]=answer_blocks(raw)
                    row["score"]=score
                    matches.append(row)
                self.send_json({"tags":list(tag_model.labels.inverse_transform(pred)[0]),"matches":matches,"mode":selected})
                return
            if selected == "precision":
                tags = tag_model.labels.inverse_transform(pred)[0] if body.get("tagAware",True) else ()
                ranked = state["precision_search"].search(clean(body.get("title","")),q,tags)
            else:
                ranked = state["hybrid"].search(clean(body.get("title","")),q,tag_aware=body.get("tagAware",True),use_bm25=selected=="bm25") if selected in ("hybrid","bm25") else m.retrieve(q,tag_aware=body.get("tagAware",True))
            matches = [{"title":r.title,"score":s,"answer":answer_text(r.answer),"blocks":answer_blocks(r.answer),"tags":r.tags,"votes":int(r.answer_score),"id":int(r.Id),"answerId":int(r.answer_id)} for r,s in ranked]
            self.send_json({"tags":list(tag_model.labels.inverse_transform(pred)[0]),"matches":matches,"mode":selected})
        except Exception as exc:
            self.send_json({"error":str(exc)},400)

if __name__ == "__main__":
    Thread(target=prepare, daemon=True).start()
    print("Open http://localhost:8000")
    ThreadingHTTPServer(("127.0.0.1",8000),Handler).serve_forever()
