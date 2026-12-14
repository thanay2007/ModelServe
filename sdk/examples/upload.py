"""Run from the project root with python -m sdk.examples.upload."""

import os
from uuid import uuid4

from sdk.python.modelserve import ModelServe


def main():
    client = ModelServe(
        os.getenv("MODELSERVE_URL", "http://127.0.0.1:8000"), os.getenv("MODELSERVE_KEY")
    )
    name = "flowers-" + uuid4().hex[:8]
    model = client.upload(name, "models/iris.onnx", labels=["setosa", "versicolor", "virginica"])
    print("Active version", model["version"])
    print("POST", client.url + f"/models/{name}/predict")
    client.warm(name)
    key = client.prediction_key(name)
    app = ModelServe(os.getenv("MODELSERVE_URL", "http://127.0.0.1:8000"), key)
    result = app.predict(name, [5.1, 3.5, 1.4, 0.2], budget_ms=5000)
    print(result["prediction"]["scores"][0], result["request_id"])


if __name__ == "__main__":
    main()
