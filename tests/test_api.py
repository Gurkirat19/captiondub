import sys; sys.path.insert(0, ".")
from fastapi.testclient import TestClient
from app.main import app
c = TestClient(app)

def test_health(): assert c.get("/api/health").json()["status"] == "ok"

def test_job_flow_captions_and_downloads():
    r = c.post("/api/jobs", json={"url": "https://youtu.be/dQw4w9WgXcQ", "translate": True})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["video_id"] == "dQw4w9WgXcQ" and d["segments"]
    assert d["segments"][0]["translated"]
    srt = c.get(d["downloads"]["srt"]); assert srt.status_code == 200 and "-->" in srt.text
    vtt = c.get(d["downloads"]["vtt_en"]); assert vtt.text.startswith("WEBVTT")
    assert c.get(d["downloads"]["audio"]).status_code == 200
    assert c.get(f"/api/jobs/{d['id']}").status_code == 200

def test_bad_url_rejected():
    assert c.post("/api/jobs", json={"url": "https://example.com/x"}).status_code == 422

def test_download_allowlist():
    r = c.post("/api/jobs", json={"url": "https://youtu.be/dQw4w9WgXcQ"})
    jid = r.json()["id"]
    assert c.get(f"/api/jobs/{jid}/download/../jobs.db").status_code in (404, 405)
    assert c.get(f"/api/jobs/{jid}/download/evil.sh").status_code == 404
