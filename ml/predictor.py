"""Store decision trees as plain numbers. Never load executable model pickles."""

import json
import time
from pathlib import Path

import numpy as np

from ml.profiling import hardware, summaries

FEATURES = ["parameters", "size", "elements", "batch", "int8"]


def features(row):
    return [row[k] for k in FEATURES[:4]] + [int(row["precision"] == "INT8")]


def freeze(reg):
    trees = []
    for est in reg.estimators_.flat:
        t = est.tree_
        trees.append(
            list(
                zip(
                    t.feature.tolist(),
                    t.threshold.tolist(),
                    t.children_left.tolist(),
                    t.children_right.tolist(),
                    (t.value.ravel() * reg.learning_rate).tolist(),
                )
            )
        )
    return {"bias": float(reg.init_.constant_.item()), "trees": trees}


def evaluate(forest, x):
    total = forest["bias"]
    for tree in forest["trees"]:
        i = 0
        while tree[i][0] >= 0:
            feature, threshold, left, right, _ = tree[i]
            i = left if x[feature] <= threshold else right
        total += tree[i][4]
    return max(0.000001, total)


def train(rows):
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_pinball_loss

    runs = max(r["run"] for r in rows) + 1
    assert runs >= 6
    a = [r for r in rows if r["run"] < runs - 3]
    b = [r for r in rows if r["run"] == runs - 3]
    c = [r for r in rows if r["run"] > runs - 3]
    X, Y = [[features(r) for r in a], np.array([r["execution_ms"] for r in a])]
    table = {(r["model"], r["batch"]): r["mean"] for r in summaries(a)}
    scores = []
    fitted = {}
    for name, reg in [
        ("Global mean", None),
        ("Lookup", None),
        ("Linear", LinearRegression()),
        ("Random forest", RandomForestRegressor(n_estimators=24, max_depth=8, random_state=42)),
        (
            "Gradient boosting",
            GradientBoostingRegressor(n_estimators=45, random_state=42, loss="absolute_error"),
        ),
        (
            "Quantile 95",
            GradientBoostingRegressor(n_estimators=60, random_state=42, loss="quantile", alpha=0.95),
        ),
    ]:
        if reg is not None:
            reg.fit(X, Y)
            fitted[name] = reg

        def predict(records):
            if reg is not None:
                return reg.predict([features(r) for r in records])
            if name == "Lookup":
                return np.array([table[r["model"], r["batch"]] for r in records])
            return np.full(len(records), Y.mean())

        val = predict(b)
        truth = np.array([r["execution_ms"] for r in c])
        start = time.perf_counter_ns()
        p = predict(c)
        overhead = (time.perf_counter_ns() - start) / 1000 / len(c)
        err = np.abs(p - truth)
        scores.append(
            dict(
                name=name,
                mae=err.mean(),
                rmse=np.sqrt(np.mean(err**2)),
                relative=np.mean(err / truth),
                validation_mae=np.mean(np.abs(val - [r["execution_ms"] for r in b])),
                coverage=np.mean(truth <= p),
                pinball=mean_pinball_loss(truth, p, alpha=0.95),
                bulk_us=overhead,
            )
        )
    point = freeze(fitted["Gradient boosting"])
    high = freeze(fitted["Quantile 95"])
    start = time.perf_counter_ns()
    test = [
        dict(
            model=r["model"],
            batch=r["batch"],
            actual=r["execution_ms"],
            predicted=evaluate(point, features(r)),
            upper=evaluate(high, features(r)),
        )
        for r in c
    ]
    elapsed = (time.perf_counter_ns() - start) / 1000 / len(c)
    return dict(
        version=str(time.time_ns()),
        hardware=hardware(),
        features=FEATURES,
        runs=runs,
        count=len(rows),
        scores=scores,
        overhead_us=elapsed,
        importance=fitted["Gradient boosting"].feature_importances_.tolist(),
        test=test,
        profiles=summaries(rows),
        point=point,
        high=high,
    )


class Predictor:
    def __init__(self, path=Path("experiments/predictor.json")):
        self.data = json.loads(path.read_text()) if path.exists() else {}
        self.compatible = self.data.get("hardware") == hardware()
        self.table = {}
        if self.compatible:
            for row in self.data["profiles"]:
                self.table[row["checksum"], row["batch"]] = row

    def predict(self, m, n):
        row = self.table.get((m["checksum"], n))
        if not row or m["provider"] != self.data["hardware"]["provider"]:
            return None
        x = features(dict(m, batch=n, elements=int(np.prod(m["shape"]))))
        point = evaluate(self.data["point"], x)
        q = evaluate(self.data["high"], x)
        return dict(predicted=point, upper=max(point, q, row["p95"]), q95=q, measured=row["mean"])

    def estimate(self, m, n, ml):
        if ml:
            result = self.predict(m, n)
            if result:
                return result["upper"], "gradient boost + p95 floor"
        row = self.table.get((m["checksum"], n))
        if row and m["provider"] == self.data["hardware"]["provider"]:
            return row["p95"], "profile p95"
        return None

    def report(self):
        return dict(
            {k: v for k, v in self.data.items() if k not in ("point", "high")},
            compatible=self.compatible,
        )
