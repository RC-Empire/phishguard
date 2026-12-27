"""Integration tests for the PhishGuard FastAPI server."""

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_home_returns_html():
    res = client.get("/")
    assert res.status_code == 200
    assert "PhishGuard" in res.text


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_predict_url_safe_vs_phishing():
    safe = client.post("/predict/url", json={"url": "https://github.com/login"})
    assert safe.status_code == 200
    safe_data = safe.json()
    assert safe_data["verdict"] == "Safe"
    assert 0 <= safe_data["risk_percent"] < 35

    phish = client.post(
        "/predict/url",
        json={"url": "http://jmks4cdrun-ylpxtpli-7r4p8g-jmk80c.pages.dev/"},
    )
    assert phish.status_code == 200
    phish_data = phish.json()
    assert phish_data["verdict"] == "Likely Phishing"
    assert phish_data["risk_percent"] > 65
    assert len(phish_data["reasons"]) > 0


def test_predict_url_rejects_blank_and_missing():
    blank = client.post("/predict/url", json={"url": "   "})
    assert blank.status_code == 400

    missing = client.post("/predict/url", json={})
    assert missing.status_code == 422
