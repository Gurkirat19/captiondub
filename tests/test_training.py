import json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent

def test_artifacts_and_metrics_exist():
    for p in ["models/sentiment_nb.json", "models/tfidf_index.json",
              "models/confidence_calibration.json", "reports/metrics.json"]:
        assert (ROOT / p).exists(), p
    m = json.loads((ROOT / "reports/metrics.json").read_text())
    assert m["retrieval_tfidf"]["queries"] == 16
    assert 0 <= m["sentiment"]["naive_bayes_trained"]["accuracy"] <= 1

def test_metrics_endpoint():
    from fastapi.testclient import TestClient
    from app.main import app
    r = TestClient(app).get("/api/models/metrics")
    assert r.status_code == 200 and "wer_check" in r.json()
