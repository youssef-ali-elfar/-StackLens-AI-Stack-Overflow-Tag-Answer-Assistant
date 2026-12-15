# StackLens AI

**Stack Overflow Tag & Answer Assistant** · Team Kahkaya · AI407 Natural Language Processing

StackLens suggests up to five tags for a programming question and retrieves related Stack Overflow threads. Each result includes the highest-scoring available community answer, code snippets where available, and a link to the original post.

[Quick start](#quick-start) · [Search modes](#search-modes) · [Evaluation](#evaluation) · [Code guide](#code-guide)

> **Try it** — *How do I merge two pandas DataFrames on a common column?*  
> Add `Both tables have customer_id. I want to keep every row from the left table.` Compare the default hybrid search with smart reranking. Check whether the answer explains a left join or simply mentions `merge`.

## Quick start

Use Python 3.12 and Git. These commands run in Windows PowerShell.

### 1. Install the dependencies

```powershell
git clone https://github.com/youssef-ali-elfar/-StackLens-AI-Stack-Overflow-Tag-Answer-Assistant.git StackLens-AI
Set-Location StackLens-AI
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force data
```

### 2. Add StackSample

Download [StackSample from Kaggle](https://www.kaggle.com/datasets/stackoverflow/stacksample). Extract the three files directly into the project’s `data` folder.

- `data/Questions.csv`
- `data/Answers.csv`
- `data/Tags.csv`

The dataset and trained models are excluded from Git. Keep the [validation results](results/validation.csv) in place. The app reads them to select the tag classifier.

### 3. Start the local app

```powershell
& .\.venv\Scripts\python.exe web.py
```

Open [localhost:8000](http://localhost:8000) and wait for **Ready**. On the first launch, StackLens prepares the data, trains the models and caches them under `models/`. Later launches reuse compatible caches. Check [startup status](http://localhost:8000/api/status) if the page is still loading.

### 4. Enable expanded search and smart reranking

After the first launch, run this once from a second terminal in the project folder. The index builder requires the extracted CSVs and SQLite with FTS5 support.

```powershell
& .\.venv\Scripts\python.exe expanded_search.py
```

This creates `models/expanded.sqlite`. The default hybrid search works without this index.

## Search modes

| Mode | How it ranks results |
| --- | --- |
| **Hybrid** · default | Combines title TF-IDF (65%), full-text TF-IDF (25%) and Word2Vec similarity (10%). |
| Expanded corpus | Searches a larger SQLite FTS5 index and scores matches on technical identifiers, text, tags and votes. |
| Smart answer reranking | Reorders expanded candidates using evidence in the answer, including function calls and exception names. |
| BM25 + hybrid | Adds BM25 to account for term frequency, rarity and document length. |
| Precision · experimental | Expands query terms and applies stricter filters. It can return fewer than five results. |
| Original cosine | Compares TF-IDF vectors using cosine similarity. |

The tag classifier learns a separate linear SVM for each of the 20 most frequent training tags. It returns up to five positive scores and can abstain. The original hybrid filter uses its own predictor, so its filtering tags can differ from the suggestions shown in the interface.

## Evaluation

### Tag prediction

A seeded sample of 100,000 questions yielded **87,329** records after matching tags and answers and removing exact normalized duplicates. The split contained 61,130 training, 13,099 validation and 13,100 test questions.

We compared eight configurations across three seeds and selected configuration 6 by mean validation macro-F1. It uses title and body text, TF-IDF unigrams and bigrams, English stopword removal and one-vs-rest linear SVMs with `C=1`.

| Held-out test results | Micro-F1 | Macro-F1 |
| --- | ---: | ---: |
| Five most frequent tags | 0.1406 | 0.0382 |
| **Selected classifier** | **0.6278** | **0.5760** |

Including the question body improved validation macro-F1 by 9.10 percentage points over title alone. Removing stopwords added only about 0.08 points over the full-text baseline.

[Validation runs](results/validation.csv) · [Final test runs](results/test.csv)

### Answer retrieval

We evaluated eight methods on the same **200 validation queries**. A hit means the retrieved question shared at least one retained reference tag with the query. **Tag overlap cannot establish whether an answer solves the problem.** Review the source and test any code before using it.

| Method | Hit@5 | Precision@5 | MRR |
| --- | ---: | ---: | ---: |
| Hybrid | 0.905 | 0.752 | **0.822** |
| BM25 + hybrid | 0.895 | 0.753 | 0.816 |
| Tag-aware | 0.865 | **0.769** | 0.802 |
| Original cosine | 0.780 | 0.469 | 0.579 |
| Word2Vec only | 0.845 | 0.491 | 0.651 |
| Precision experiment | 0.405 | 0.219 | 0.387 |
| Expanded corpus | **0.925** | 0.670 | 0.793 |
| Smart reranking | 0.915 | 0.669 | 0.815 |

**Hit@5** tracks whether any of the first five results matched. **Precision@5** counts matches divided by five, including empty slots as misses. **MRR** rewards an earlier first match, which is why Hybrid is the default.

The expanded index held 214,828 questions after excluding held-out IDs and exact text matches. Its larger candidate pool affects comparisons with the original index. On the same expanded index, reranking improved MRR from 0.793 to 0.815 while reducing Hit@5 by one percentage point.

## Code guide

| Start here | Responsibility |
| --- | --- |
| [data.py](data.py) | Sampling, joins, HTML cleanup, deduplication and splits |
| [engine.py](engine.py) · [deploy.py](deploy.py) | Text vectors, classification and model selection |
| [hybrid.py](hybrid.py) · [precision_search.py](precision_search.py) | Ranking and query expansion |
| [expanded_search.py](expanded_search.py) · [smart_rerank.py](smart_rerank.py) | FTS5 indexing and answer reranking |
| [web.py](web.py) · [web.html](web.html) · [dashboard.py](dashboard.py) | Local server, interface and metrics |
| [notebooks](notebooks/) · [results](results/) | Walkthroughs and saved experiments |

### Run the classification experiments

```powershell
& .\.venv\Scripts\python.exe experiments.py
& .\.venv\Scripts\python.exe experiments.py --final
```

The runner resumes saved runs. For a fresh experiment, use a separate copy of the project with an empty `results/` folder. Final evaluation requires 24 completed, converged validation runs.

## Data and attribution

StackLens retrieves existing community answers from the [StackSample dataset](https://www.kaggle.com/datasets/stackoverflow/stacksample). Follow each answer’s source link for the original author, discussion and attribution details. Older examples may rely on outdated libraries or language versions.
