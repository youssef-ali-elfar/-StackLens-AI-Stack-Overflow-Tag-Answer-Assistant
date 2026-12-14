from pathlib import Path
import hashlib
import joblib
import pandas as pd
from engine import Engine

def load_tag_model(base, validation_path, folder, corpus_signature):
    # Select strictly using validation, never the test metrics.
    runs = pd.read_csv(validation_path)
    if len(runs.drop_duplicates(["config","seed"])) != 24 or not runs.converged.eq(True).all():
        raise ValueError("Expected 24 converged validation runs")
    best = int(runs.groupby("config").macro_f1.mean().idxmax())
    if best != 6:
        raise ValueError("This deployment is configured for the observed winner, config 6")
    key = hashlib.sha256((corpus_signature + "|config6|seed42").encode()).hexdigest()
    path = folder / "best_tags.joblib"
    if path.exists():
        try:
            old_key, model = joblib.load(path)
            if old_key == key:
                return model
        except Exception:
            pass
    model = Engine(base.train, list(base.labels.classes_), "tfidf", "svm", "text", 42, (1,2), "english", 1)
    tmp = path.with_suffix(".tmp")
    joblib.dump((key,model), tmp, compress=3)
    tmp.replace(path)
    return model
