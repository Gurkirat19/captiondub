# CaptionDub training & evaluation report

> Dataset: `data/eval_dataset.json` — small hand-written synthetic sample.
> These are smoke-test metrics to verify the ML code works; they do **not**
> estimate real-world performance. No pretrained model was fine-tuned;
> Whisper/Gemini/edge-tts remain optional plug-ins.

## Sentiment (held-out test, n=18, train n=42)
| Model | Accuracy | Macro F1 |
|---|---|---|
| Naive Bayes (trained from scratch, `models/sentiment_nb.json`) | 0.6667 | 0.6556 |
| Lexicon baseline (current app) | 1.0 | 1.0 |

## TF-IDF retrieval (corpus 24 docs, 16 queries, vocab 144)
Recall@1 1.0 · Recall@3 1.0 · MRR@5 1.0
Fitted index saved to `models/tfidf_index.json`.

## WER implementation check (8 known pairs)
Mean WER 0.3458 · mean word accuracy 0.6542

## Confidence calibration (simulated, seed 42, n=200)
Assumption stated in `training/train.py`: ASR error probability grows with
|wpm − 150|. Pearson r(confidence, accuracy) = 0.7054;
MAE raw 0.0877 → after linear calibration
`accuracy ≈ 0.8678·conf + 0.1475` MAE 0.0774.
Saved to `models/confidence_calibration.json`. This validates the heuristic
moves in the right direction under the stated simulation — it is not
measured ASR calibration.

Reproduce: `python training/train.py` → `reports/metrics.json`
