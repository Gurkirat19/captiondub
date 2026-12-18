import sys; sys.path.insert(0, ".")
from app.pipeline import Segment, fetch_transcript, translate_segments
from app.ml import (word_error_rate, segment_confidence, alignment_metrics,
                    TfidfIndex, semantic_search, summarise, chapters,
                    sentiment, analyse, MODEL_REGISTRY)
from fastapi.testclient import TestClient
from app.main import app
c = TestClient(app)

def demo():
    segs, src = fetch_transcript("dQw4w9WgXcQ")
    translate_segments(segs, "en", src)
    return segs

def test_wer_exact_and_errors():
    assert word_error_rate("hello world", "hello world")["wer"] == 0
    r = word_error_rate("the cat sat down", "the dog sat")  # 1 sub + 1 del / 4
    assert r["wer"] == 0.5 and r["edits"] == 2
    assert word_error_rate("", "anything")["wer"] is None

def test_confidence_and_metrics():
    segs = demo()
    assert all(0.5 <= segment_confidence(s) <= 0.99 for s in segs)
    m = alignment_metrics(segs)
    assert m["segments"] == len(segs) and m["words"] > 0
    assert 0 < m["speech_coverage"] <= 1 and m["wer"]["wer"] is None
    m2 = alignment_metrics(segs, " ".join(s.translated for s in segs))
    assert m2["wer"]["wer"] == 0

def test_tfidf_semantic_search():
    segs = demo()
    hits = semantic_search(segs, "download captions link")
    assert hits and hits[0]["score"] > 0 and "start" in hits[0]
    assert TfidfIndex(["cats and dogs", "stocks and bonds"]).search("cats")[0]["index"] == 0

def test_summary_chapters_sentiment():
    segs = demo()
    assert summarise(segs)
    ch = chapters(segs)
    assert ch and ch[0]["start"] == segs[0].start
    s = sentiment([Segment(0, 2, "x", "great amazing thank you"),
                   Segment(2, 4, "y", "bad error failed")])
    assert s["per_segment"][0]["label"] == "positive"
    assert s["per_segment"][1]["label"] == "negative"

def test_analyse_sets_confidence():
    segs = demo(); a = analyse(segs)
    assert all(s.confidence > 0 for s in segs)
    assert a["summary"] and a["chapters"] and "metrics" in a

def test_model_registry_covers_domain():
    stages = {m["stage"] for m in MODEL_REGISTRY}
    assert {"asr", "translation", "tts", "embeddings", "nlp"} <= stages

def test_api_ml_endpoints():
    assert c.get("/api/models").json()["models"]
    assert c.get("/api/pipeline").json()["stages"]
    assert c.post("/api/metrics/wer", json={
        "reference": "hello world", "hypothesis": "hello there"}).json()["wer"] == 0.5
    d = c.post("/api/jobs", json={"url": "https://youtu.be/dQw4w9WgXcQ",
        "reference_text": "hello friends today we will build a new project"}).json()
    assert d["pipeline_stages"] and d["analysis"]["metrics"]["wer"]["wer"] is not None
    assert d["segments"][0]["confidence"] > 0
    hits = c.post(f"/api/jobs/{d['id']}/search",
                  json={"query": "download captions"}).json()["hits"]
    assert hits
    assert c.get("/docs").status_code == 200
