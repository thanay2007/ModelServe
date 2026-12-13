import json
from pathlib import Path

from backend.app.catalog import bundled
from ml.predictor import train
from ml.profiling import profile, write_csv


def generate(dest):
    dest.mkdir(parents=True, exist_ok=True)
    rows = profile(list(bundled()))
    write_csv(dest / "measurements.csv", rows)
    result = train(rows)
    (dest / "predictor.json").write_text(json.dumps(result))
    return result["scores"]


if __name__ == "__main__":
    print(generate(Path("experiments")))
