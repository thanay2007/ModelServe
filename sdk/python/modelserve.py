"""Small synchronous client using the public REST contract."""

from pathlib import Path
from urllib.parse import quote

import httpx


class ModelServe:
    def __init__(self, url="http://localhost:8000", key=None):
        self.url = url.rstrip("/") + "/api/v1"
        self.headers = {"Authorization": "Bearer " + key} if key else {}

    def _post(self, path, **kwargs):
        res = httpx.post(self.url + path, headers=self.headers, timeout=60, **kwargs)
        res.raise_for_status()
        return res.json()

    def upload(self, model, path, *, task="tabular", labels=(), new_version=False):
        """Validate and activate a new model or explicitly publish its next version."""
        fields = {"task": task, "labels": ",".join(labels)}
        route = "/models"
        if new_version:
            route += "/" + quote(model, safe="") + "/versions"
        else:
            fields["name"] = model
        file = Path(path)
        with file.open("rb") as stream:
            return self._post(route, data=fields, files={"file": (file.name, stream)})

    def predict(self, model, value, **options):
        route = f"/models/{quote(model, safe='')}/predict"
        return self._post(route, json={"input": value, **options})

    def rollback(self, model):
        return self._post(f"/models/{quote(model, safe='')}/rollback")

    def prediction_key(self, model):
        return self._post("/api-keys", params={"model": model})["token"]

    def warm(self, model):
        return self._post(f"/models/{quote(model, safe='')}/warm")
