"""CaptionDub API — AI/ML pipeline: ASR → NLP translation → TTS → analytics.
Interactive API docs (OpenAPI/Swagger) at /docs, ReDoc at /redoc."""
import time
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from .pipeline import (parse_youtube_url, fetch_transcript, translate_segments,
                       to_srt, to_vtt, synth_demo_voice, make_dubbed_video, Segment)
from . import store
from .ml import MODEL_REGISTRY, analyse, semantic_search, word_error_rate

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"; OUT.mkdir(exist_ok=True)
app = FastAPI(
    title="CaptionDub — AI/ML captioning, translation & dubbing pipeline",
    description="Whisper ASR → NLP translation (Gemini/Groq) → neural TTS, "
                "with WER/confidence metrics, TF-IDF semantic search, "
                "extractive summary, chapters and sentiment. Zero-key demo mode included.",
    version="2.0.0")

class JobIn(BaseModel):
    url: str
    translate: bool = True
    target_language: str = "en"
    reference_text: str = ""   # optional ground truth → WER score

class SearchIn(BaseModel):
    query: str
    top_k: int = 3

class WerIn(BaseModel):
    reference: str
    hypothesis: str

@app.get("/api/health", tags=["system"])
def health(): return {"status": "ok", "service": "captiondub", "version": "2.0.0"}

@app.get("/api/models", tags=["ml"])
def models():
    """Model registry: every ML stage, its model, fallback and install step."""
    return {"models": MODEL_REGISTRY}

@app.get("/api/models/metrics", tags=["ml"])
def model_metrics():
    """Training/evaluation metrics from training/train.py (synthetic sample)."""
    import json as _json
    p = ROOT / "reports/metrics.json"
    if not p.exists():
        raise HTTPException(404, "run python training/train.py first")
    return _json.loads(p.read_text())

@app.get("/api/pipeline", tags=["ml"])
def pipeline_info():
    return {"stages": [
        {"stage": "asr", "model": "Whisper", "in": "audio / YouTube link",
         "out": "timestamped segments", "metric": "WER, confidence proxy"},
        {"stage": "translation", "model": "Gemini / Llama-3.3-70B",
         "in": "segments", "out": "English segments", "metric": "segment coverage"},
        {"stage": "tts", "model": "edge-tts neural voice",
         "in": "English segments", "out": "timed dubbed audio/video",
         "metric": "alignment coverage, avg gap"},
        {"stage": "embeddings", "model": "TF-IDF (from scratch)",
         "in": "transcript", "out": "semantic search hits", "metric": "cosine score"},
        {"stage": "nlp", "model": "Extractive summary + sentiment lexicon",
         "in": "transcript", "out": "summary, chapters, sentiment", "metric": "—"},
    ]}

@app.post("/api/metrics/wer", tags=["ml"])
def wer(body: WerIn):
    """Word Error Rate = (substitutions + deletions + insertions) / reference words."""
    return word_error_rate(body.reference, body.hypothesis)

@app.post("/api/jobs", tags=["jobs"])
def create_job(body: JobIn):
    try:
        vid = parse_youtube_url(body.url)
    except ValueError as e:
        raise HTTPException(422, str(e))
    stages = []
    def stage(name, model, fn):
        t0 = time.perf_counter(); out = fn()
        stages.append({"stage": name, "model": model, "status": "done",
                       "latency_ms": round((time.perf_counter() - t0) * 1000, 1)})
        return out

    segments, source = stage(
        "asr", "Whisper ASR / YouTube captions", lambda: fetch_transcript(vid))
    if body.translate:
        stage("translation", "Gemini / Llama-3.3-70B (Groq) NLP",
              lambda: translate_segments(segments, body.target_language, source))
    analysis = stage("nlp-analytics", "TF-IDF + extractive NLP",
                     lambda: analyse(segments, body.reference_text))
    jid = store.create(vid, body.url, source, segments, analysis)
    d = OUT / jid; d.mkdir(exist_ok=True)
    (d / "captions.srt").write_text(to_srt(segments), encoding="utf-8")
    (d / "captions.vtt").write_text(to_vtt(segments), encoding="utf-8")
    (d / "captions-en.srt").write_text(to_srt(segments, True), encoding="utf-8")
    (d / "captions-en.vtt").write_text(to_vtt(segments, True), encoding="utf-8")
    stage("tts", "edge-tts neural voice / demo tone",
          lambda: synth_demo_voice(segments, d / "dubbed-audio.wav"))
    try:
        make_dubbed_video(d / "dubbed-audio.wav", d / "captions-en.srt",
                          d / "dubbed-video.mp4", f"Dubbed - {vid}")
        video = f"/api/jobs/{jid}/download/dubbed-video.mp4"
    except Exception:
        video = None
    return {"id": jid, "video_id": vid, "source": source, "status": "done",
            "pipeline_stages": stages, "analysis": analysis,
            "segments": [s.to_dict() for s in segments],
            "downloads": {"srt": f"/api/jobs/{jid}/download/captions.srt",
                          "vtt": f"/api/jobs/{jid}/download/captions.vtt",
                          "srt_en": f"/api/jobs/{jid}/download/captions-en.srt",
                          "vtt_en": f"/api/jobs/{jid}/download/captions-en.vtt",
                          "audio": f"/api/jobs/{jid}/download/dubbed-audio.wav",
                          "video": video}}

@app.get("/api/jobs", tags=["jobs"])
def jobs(): return store.list_jobs()

@app.get("/api/jobs/{jid}", tags=["jobs"])
def job(jid: str):
    j = store.get(jid)
    if not j: raise HTTPException(404, "job not found")
    return j

@app.post("/api/jobs/{jid}/search", tags=["ml"])
def search(jid: str, body: SearchIn):
    """Semantic search over the transcript (TF-IDF embeddings + cosine)."""
    j = store.get(jid)
    if not j: raise HTTPException(404, "job not found")
    segs = [Segment(s["start"], s["end"], s["text"], s.get("translated", ""))
            for s in j["segments"]]
    return {"query": body.query, "model": "TF-IDF embeddings + cosine similarity",
            "hits": semantic_search(segs, body.query, max(1, min(10, body.top_k)))}

ALLOWED = {"captions.srt","captions.vtt","captions-en.srt","captions-en.vtt",
           "dubbed-audio.wav","dubbed-video.mp4"}
@app.get("/api/jobs/{jid}/download/{name}", tags=["jobs"])
def download(jid: str, name: str):
    if name not in ALLOWED: raise HTTPException(404, "unknown file")
    p = OUT / jid / name
    if not p.exists(): raise HTTPException(404, "file not generated")
    return FileResponse(p, filename=f"{jid}-{name}")

app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
