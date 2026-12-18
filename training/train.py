"""Train/evaluate CaptionDub ML components on the labelled sample set.

Honest scope: data/eval_dataset.json is a small hand-written synthetic set.
Metrics are smoke-test numbers, NOT real-world performance estimates.
Trains: multinomial Naive Bayes sentiment (from scratch), TF-IDF index fit,
confidence->accuracy linear calibration on simulated ASR errors.
Evaluates: lexicon vs NB sentiment (held-out), TF-IDF retrieval Recall@k/MRR,
WER implementation vs known pairs.
Usage: python training/train.py
"""
import json, math, random, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.ml import TfidfIndex, sentiment, tokens, word_error_rate, segment_confidence
from app.pipeline import Segment

DATA = json.loads((ROOT / "data/eval_dataset.json").read_text())

# ---------- Naive Bayes sentiment (trained from scratch) ----------
def train_nb(rows):
    classes = sorted({label for _, label in rows})
    doc_counts, word_counts, totals, vocab = Counter(), defaultdict(Counter), Counter(), set()
    for text, label in rows:
        doc_counts[label] += 1
        for t in tokens(text):
            word_counts[label][t] += 1; totals[label] += 1; vocab.add(t)
    return {"classes": classes, "doc_counts": dict(doc_counts),
            "word_counts": {k: dict(v) for k, v in word_counts.items()},
            "totals": dict(totals), "vocab": sorted(vocab)}

def predict_nb(model, text):
    n_docs = sum(model["doc_counts"].values()); v = len(model["vocab"])
    best, best_score = None, -1e18
    for c in model["classes"]:
        score = math.log(model["doc_counts"][c] / n_docs)
        for t in tokens(text):
            score += math.log((model["word_counts"][c].get(t, 0) + 1) / (model["totals"][c] + v))
        if score > best_score: best, best_score = c, score
    return best

def classification_metrics(y_true, y_pred, labels):
    acc = sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)
    per = {}
    for lab in labels:
        tp = sum(a == lab and b == lab for a, b in zip(y_true, y_pred))
        fp = sum(a != lab and b == lab for a, b in zip(y_true, y_pred))
        fn = sum(a == lab and b != lab for a, b in zip(y_true, y_pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        per[lab] = {"precision": round(prec, 4), "recall": round(rec, 4),
                    "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0}
    return {"accuracy": round(acc, 4),
            "macro_f1": round(sum(v["f1"] for v in per.values()) / len(per), 4),
            "per_class": per, "n": len(y_true)}

rows = [tuple(r) for r in DATA["sentiment"]]
# stratified deterministic split: every 3rd per class -> test
by_class = defaultdict(list)
for r in rows: by_class[r[1]].append(r)
train_rows, test_rows = [], []
for lab, items in by_class.items():
    for i, r in enumerate(items):
        (test_rows if i % 3 == 2 else train_rows).append(r)
nb = train_nb(train_rows)
labels = sorted(by_class)
nb_pred = [predict_nb(nb, t) for t, _ in test_rows]
lex_pred = [sentiment([Segment(0, 3, t)])["overall_label"] for t, _ in test_rows]
y = [lab for _, lab in test_rows]
sentiment_eval = {"train_n": len(train_rows), "test_n": len(test_rows),
                  "naive_bayes_trained": classification_metrics(y, nb_pred, labels),
                  "lexicon_baseline": classification_metrics(y, lex_pred, labels)}

# ---------- TF-IDF retrieval evaluation ----------
corpus, queries = DATA["retrieval_corpus"], DATA["retrieval_queries"]
index = TfidfIndex(corpus)
r1 = r3 = rr_sum = 0
for q, gold in queries:
    hits = [h["index"] for h in index.search(q, top_k=5)]
    if hits and hits[0] == gold: r1 += 1
    if gold in hits[:3]: r3 += 1
    if gold in hits: rr_sum += 1 / (hits.index(gold) + 1)
retrieval_eval = {"corpus_docs": len(corpus), "queries": len(queries),
                  "recall_at_1": round(r1 / len(queries), 4),
                  "recall_at_3": round(r3 / len(queries), 4),
                  "mrr_at_5": round(rr_sum / len(queries), 4),
                  "vocab_size": len(index.idf)}

# ---------- WER implementation check ----------
wer_rows = []
for ref, hyp in DATA["wer_pairs"]:
    out = word_error_rate(ref, hyp)
    wer_rows.append({"reference": ref, "hypothesis": hyp, **out})
wer_eval = {"pairs": len(wer_rows),
            "mean_wer": round(sum(r["wer"] for r in wer_rows) / len(wer_rows), 4),
            "mean_word_accuracy": round(sum(r["word_accuracy"] for r in wer_rows) / len(wer_rows), 4)}

# ---------- Confidence calibration (simulated ASR errors, labelled) ----------
rng = random.Random(42)
base = ("machine learning model transcribes speech into captions for viewers "
        "watching videos in many languages around the world today").split()
points = []
for i in range(200):
    dur = rng.uniform(1.5, 6.0)
    wpm_target = rng.uniform(70, 320)
    n_words = max(3, round(wpm_target * dur / 60))
    ref_words = [base[j % len(base)] for j in range(n_words)]
    seg = Segment(0, dur, " ".join(ref_words))
    conf = segment_confidence(seg)
    # simulation assumption (stated, not measured): error prob grows as
    # speech rate deviates from 150 wpm
    p_err = min(0.6, 0.03 + abs(wpm_target - 150) / 500)
    hyp = [w if rng.random() > p_err else "um" for w in ref_words]
    acc = word_error_rate(" ".join(ref_words), " ".join(hyp))["word_accuracy"]
    points.append((conf, acc))
# linear calibration accuracy ~= a*conf + b (least squares)
mx = sum(p[0] for p in points) / len(points); my = sum(p[1] for p in points) / len(points)
a = sum((x - mx) * (yy - my) for x, yy in points) / sum((x - mx) ** 2 for x, _ in points)
b = my - a * mx
mae_raw = sum(abs(c - acc) for c, acc in points) / len(points)
mae_cal = sum(abs(min(1, max(0, a * c + b)) - acc) for c, acc in points) / len(points)
corr_num = sum((x - mx) * (yy - my) for x, yy in points)
corr = corr_num / math.sqrt(sum((x - mx) ** 2 for x, _ in points) *
                            sum((yy - my) ** 2 for _, yy in points))
bins = {}
for c, acc in points:
    bins.setdefault(round(c, 1), []).append(acc)
calibration = {"method": "simulated ASR errors (seed 42); error prob assumed to grow with |wpm-150|",
               "n_segments": len(points), "pearson_r_confidence_vs_accuracy": round(corr, 4),
               "mae_raw_confidence": round(mae_raw, 4),
               "mae_after_linear_calibration": round(mae_cal, 4),
               "calibration": {"a": round(a, 4), "b": round(b, 4)},
               "bins": {str(k): {"n": len(v), "mean_accuracy": round(sum(v) / len(v), 4)}
                        for k, v in sorted(bins.items())}}

metrics = {"dataset": "data/eval_dataset.json (hand-written synthetic sample; smoke metrics only)",
           "sentiment": sentiment_eval, "retrieval_tfidf": retrieval_eval,
           "wer_check": wer_eval, "confidence_calibration": calibration}

(ROOT / "models").mkdir(exist_ok=True); (ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "models/sentiment_nb.json").write_text(json.dumps(nb, indent=1))
(ROOT / "models/tfidf_index.json").write_text(json.dumps(
    {"docs": corpus, "idf": index.idf}, indent=1))
(ROOT / "models/confidence_calibration.json").write_text(json.dumps(calibration, indent=1))
(ROOT / "reports/metrics.json").write_text(json.dumps(metrics, indent=1))

s, r, w, c = sentiment_eval, retrieval_eval, wer_eval, calibration
md = f"""# CaptionDub training & evaluation report

> Dataset: `data/eval_dataset.json` — small hand-written synthetic sample.
> These are smoke-test metrics to verify the ML code works; they do **not**
> estimate real-world performance. No pretrained model was fine-tuned;
> Whisper/Gemini/edge-tts remain optional plug-ins.

## Sentiment (held-out test, n={s['test_n']}, train n={s['train_n']})
| Model | Accuracy | Macro F1 |
|---|---|---|
| Naive Bayes (trained from scratch, `models/sentiment_nb.json`) | {s['naive_bayes_trained']['accuracy']} | {s['naive_bayes_trained']['macro_f1']} |
| Lexicon baseline (current app) | {s['lexicon_baseline']['accuracy']} | {s['lexicon_baseline']['macro_f1']} |

## TF-IDF retrieval (corpus {r['corpus_docs']} docs, {r['queries']} queries, vocab {r['vocab_size']})
Recall@1 {r['recall_at_1']} · Recall@3 {r['recall_at_3']} · MRR@5 {r['mrr_at_5']}
Fitted index saved to `models/tfidf_index.json`.

## WER implementation check ({w['pairs']} known pairs)
Mean WER {w['mean_wer']} · mean word accuracy {w['mean_word_accuracy']}

## Confidence calibration (simulated, seed 42, n={c['n_segments']})
Assumption stated in `training/train.py`: ASR error probability grows with
|wpm − 150|. Pearson r(confidence, accuracy) = {c['pearson_r_confidence_vs_accuracy']};
MAE raw {c['mae_raw_confidence']} → after linear calibration
`accuracy ≈ {c['calibration']['a']}·conf + {c['calibration']['b']}` MAE {c['mae_after_linear_calibration']}.
Saved to `models/confidence_calibration.json`. This validates the heuristic
moves in the right direction under the stated simulation — it is not
measured ASR calibration.

Reproduce: `python training/train.py` → `reports/metrics.json`
"""
(ROOT / "reports/TRAINING_REPORT.md").write_text(md)
print(json.dumps(metrics, indent=1))
