import os

from locust import HttpUser, between, task


class Visitor(HttpUser):
    wait_time = between(0.01, 0.1)

    @task
    def classify(self):
        self.client.post(
            "/api/v1/models/iris/predict",
            json={"input": [5.1, 3.5, 1.4, 0.2], "budget_ms": int(os.getenv("LOCUST_BUDGET_MS", "150"))},
            headers={"Authorization": "Bearer " + os.environ["MODELSERVE_KEY"]}
            if "MODELSERVE_KEY" in os.environ
            else {},
        )
