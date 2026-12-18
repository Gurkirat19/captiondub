# CaptionDub — AI/ML captioning, translation & dubbing pipeline

Paste any YouTube link → run a full **AI/ML + GenAI pipeline**: Whisper ASR
captions, NLP translation, neural TTS dub — with **WER/confidence metrics**,
**semantic search** over the transcript, **summary, chapters and sentiment**.
Built to match an AI/ML / GenAI / Python-backend profile. Demo mode works
with zero API keys; every fallback is labelled, never silent.

## ML pipeline

```
YouTube link
   │
   ▼  01 ASR          Whisper (faster-whisper / openai-whisper)
   │                  fallback: YouTube captions API → labelled demo transcript
   ▼  02 NLP          Gemini 2.0 Flash / Llama-3.3-70B (Groq) translation
   │                  fallback: curated demo translation + glossary
   ▼  03 Analytics    TF-IDF embeddings · extractive summary · chapters · sentiment
   ▼  04 TTS          edge-tts neural voice, timed per segment
                      fallback: zero-key placeholder tone (labelled)
   └─▶ SRT/VTT (original + English) · dubbed WAV/MP4 · metrics · search
```

| Stage | Model | Metric shown |
|---|---|---|
| ASR | Whisper | **WER** (vs optional reference), confidence proxy, speech coverage |
| Translation | Gemini / Llama-3.3-70B | segment coverage |
| Embeddings | TF-IDF from scratch + cosine | search hit scores |
| NLP analytics | Extractive summary, topic-shift chapters, lexicon sentiment | — |
| TTS | edge-tts neural voice | alignment coverage, avg gap, words/min |

**Why this matches the AI/ML domain:** speech-to-text (ASR), NLP machine
translation, text-to-speech, timestamp alignment, embedding-based retrieval
(the RAG pattern), extractive summarisation, sentiment analysis, model
evaluation (WER), and a FastAPI ML-serving backend with async-style jobs.

## Honest metrics

- **WER** = word-level Levenshtein edit distance ÷ reference words — the
  standard ASR metric. It needs a ground-truth reference transcript
  (`reference_text` in the job request); without one the UI shows "—",
  never an invented score.
- **Confidence** is a transparent heuristic proxy (speech-rate + segment
  length), labelled as such — not a model probability.
- **Embeddings** are TF-IDF built from scratch (no sklearn); production
  swap-in is sentence-transformers + ChromaDB/Pinecone behind the same API.

## Run

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
# UI http://127.0.0.1:8000 · API docs http://127.0.0.1:8000/docs
```

Optional real models:

```bash
pip install youtube-transcript-api faster-whisper edge-tts yt-dlp
cp .env.example .env   # GEMINI_API_KEY or GROQ_API_KEY for LLM translation
```

## API (OpenAPI at `/docs`, ReDoc at `/redoc`)

| Endpoint | What |
|---|---|
| `POST /api/jobs` `{url, translate, reference_text?}` | Run full ML pipeline |
| `GET /api/jobs` · `GET /api/jobs/{id}` | Jobs, segments, analysis |
| `POST /api/jobs/{id}/search` `{query, top_k}` | Semantic search (TF-IDF + cosine) |
| `POST /api/metrics/wer` `{reference, hypothesis}` | Word Error Rate |
| `GET /api/models` | Model registry: stage, model, fallback, install |
| `GET /api/pipeline` | Pipeline stages, inputs/outputs, metrics |
| `GET /api/jobs/{id}/download/captions.srt` | Downloads (`.vtt`, `captions-en.*`, `dubbed-audio.wav`, `dubbed-video.mp4`) |

Job response includes `pipeline_stages` (model + measured latency per stage),
`analysis` (metrics, summary, chapters, sentiment) and per-segment confidence.

## Tests

```bash
pip install -r requirements-dev.txt && pytest -q   # 24 tests
```

Covers URL parsing, SRT/VTT, WER, confidence/metrics, TF-IDF search,
summary/chapters/sentiment, model registry and the full API flow.

## Honest limitations

- **Copyright / rights:** only caption/dub videos you own or have permission
  to reuse. `yt-dlp` is optional, not bundled or run by default.
- Whisper ASR needs an audio file + `faster-whisper`/`openai-whisper`
  installed; by default captions come from YouTube's caption tracks or the
  labelled demo transcript — never silent fake captions.
- Demo voice is a timed placeholder tone, not speech; real voice needs
  `edge-tts`. No lip-sync. Dubbed MP4 uses a generated title card in demo mode.
- Translation without an LLM key is glossary-level; sentiment is lexicon-based.

## Resume bullets (honest)

- Built CaptionDub, an AI/ML pipeline (FastAPI): Whisper ASR → LLM translation
  (Gemini/Groq) → neural TTS dub, producing timestamped SRT/VTT captions.
- Implemented WER evaluation (word-level Levenshtein), confidence/alignment
  metrics, TF-IDF embedding semantic search, extractive summary, chapters
  and sentiment — all zero-key, from scratch where noted.
- Model registry + OpenAPI docs; 24 automated tests; labelled fallbacks for
  every stage so demo mode never fabricates model output.

## Training & deployment

`python training/train.py` trains Naive Bayes sentiment + TF-IDF index and
evaluates retrieval/WER/confidence calibration on a small labelled synthetic
sample — see `reports/TRAINING_REPORT.md` (smoke metrics, not real-world
performance; lexicon baseline beat NB on this tiny set). Deploy: see
`DEPLOYMENT.md` (Render blueprint `render.yaml`, optional Vercel frontend).
