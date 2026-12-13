"""Small synchronous client using the public REST contract."""

from urllib.parse import quote

import httpx


class ModelServe:
    def __init__(self, url="http://localhost:8000", key=None):
        self.url = url.rstrip("/") + "/api/v1"
        self.headers = {"Authorization": "Bearer " + key} if key else {}

    def predict(self, model, value, **options):
        res = httpx.post(
            f"{self.url}/models/{quote(model, safe='')}/predict",
            headers=self.headers,
            json={"input": value, **options},
            timeout=15,
        )
        res.raise_for_status()
        return res.json()
