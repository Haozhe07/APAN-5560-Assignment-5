from fastapi.testclient import TestClient
from api import app

with TestClient(app) as client:
    assert client.get("/health").json()["status"] == "ok"
    metrics = client.get("/metrics").json()
    assert metrics["after"] >= metrics["before"] and metrics["after"] >= 0.75
    for endpoint in ["/generate_with_llm", "/generate_with_rl"]:
        body = {"start_word": "Why is the sky blue?", "length": 24}
        response = client.post(endpoint, json=body)
        assert response.status_code == 200
        text = response.json()["generated_text"]
        print(endpoint, repr(text))
        if endpoint.endswith("_rl"):
            assert text.startswith("Answer:") and text[7:].strip()
        for bad in [dict(body, length=0), dict(body, start_word=" ")]:
            assert client.post(endpoint, json=bad).status_code == 422
print("API checks passed")
