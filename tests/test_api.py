from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["chunks"] > 300


def test_search_exact_identifier():
    r = client.post("/search", json={"query": "shutil.copytree", "k": 3}).json()
    assert r[0]["doc_id"] == "shutil.copytree"


def test_ask_returns_verified_citations():
    r = client.post("/ask", json={"query": "What does shutil.copytree do?"}).json()
    assert r["grounded"] and r["citations"][0]["doc_id"] == "shutil.copytree"


def test_bad_mode_is_400():
    assert client.post("/search", json={"query": "abc", "mode": "x"}).status_code == 400


def test_validation():
    assert client.post("/search", json={"query": "a"}).status_code == 422
