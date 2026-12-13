import os

from sdk.python.modelserve import ModelServe

if __name__ == "__main__":
    client = ModelServe(key=os.getenv("MODELSERVE_KEY"))
    print(client.predict("iris", [5.1, 3.5, 1.4, 0.2], budget_ms=100))
