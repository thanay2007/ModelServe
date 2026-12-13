"""Rebuild the compact offline catalogue from public datasets and local examples."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.datasets import load_digits, load_iris, make_regression
from sklearn.model_selection import train_test_split
from torch import nn

torch.manual_seed(42)
torch.set_num_threads(2)
root = Path("models")
root.mkdir(exist_ok=True)
catalog = {}


def train(name, arch, net, x, y, classes, task, dataset, **extra):
    regression = task == "regression"
    a, b, c, d = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=None if regression else y
    )
    inputs = torch.tensor(a, dtype=torch.float32)
    target = torch.tensor(c, dtype=torch.float32 if regression else torch.long)
    opt = torch.optim.Adam(net.parameters(), lr=0.012)
    loss = nn.MSELoss() if regression else nn.CrossEntropyLoss()
    for _ in range(70 if not regression else 300):
        for ids in torch.randperm(len(a)).split(64):
            opt.zero_grad()
            err = loss(net(inputs[ids]), target[ids])
            err.backward()
            opt.step()
    path = root / f"{name}.onnx"
    torch.onnx.export(
        net.eval(),
        (inputs[:1],),
        str(path),
        opset_version=17,
        dynamo=False,
        input_names=["features"],
        output_names=["output"],
        dynamic_axes={"features": {0: "batch"}, "output": {0: "batch"}},
    )
    versions = [(name, path, "FP32")]
    if name == "digit-mlp":
        dest = root / "digit-int8.onnx"
        quantize_dynamic(path, dest, weight_type=QuantType.QInt8)
        versions.append(("digit-int8", dest, "INT8"))
    for key, file, precision in versions:
        session = ort.InferenceSession(str(file), providers=["CPUExecutionProvider"])
        out = session.run(None, {"features": b.astype("float32")})[0]
        quality = float(np.mean(out.argmax(1) == d)) if not regression else None
        print(key, quality if quality else np.mean(abs(out - d)))
        catalog[key] = dict(
            architecture=arch,
            task=task,
            labels=classes,
            dataset=dataset,
            quality=quality,
            validation_size=len(d),
            mae=float(np.mean(abs(out - d))) if regression else None,
            precision=precision,
            sample=b[0].round(5).tolist(),
            **extra,
        )


digits = load_digits()
x = digits.images[:, None] / 16
for key, arch, net in [
    (
        "digit-cnn",
        "TinyConv",
        nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(512, 10),
        ),
    ),
    (
        "digit-mlp",
        "Digit MLP",
        nn.Sequential(nn.Flatten(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10)),
    ),
]:
    train(
        key,
        arch,
        net,
        x,
        digits.target,
        list(map(str, range(10))),
        "image",
        "UCI Digits",
        group="digits",
    )
iris = load_iris()
train(
    "iris",
    "Iris MLP",
    nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 3)),
    iris.data,
    iris.target,
    iris.target_names.tolist(),
    "tabular",
    "UCI Iris",
)
x, y = make_regression(n_samples=500, n_features=3, random_state=42, noise=2)
train(
    "linear",
    "Linear regressor",
    nn.Linear(3, 1),
    x,
    (y / 100)[:, None],
    [],
    "regression",
    "Synthetic linear data",
)
positive = "love loved excellent fantastic good great helpful happy amazing wonderful easy fast perfect best beautiful smooth nice brilliant enjoyable fun exciting delightful recommend awesome".split()
negative = "hate hated terrible horrible bad awful useless sad poor broken difficult slow worst ugly boring frustrating annoying disappointing waste dull confusing disappointing dislike awful".split()
vocab = sorted(set(positive + negative))
rows = []
labels = []
for i, words in enumerate([negative, positive]):
    for j, w in enumerate(words):
        for k in range(4):
            rows.append([int(v in [w, words[(j + k) % len(words)]]) for v in vocab])
            labels.append(i)
train(
    "sentiment",
    "Sentiment Lite",
    nn.Linear(len(vocab), 2),
    np.array(rows),
    np.array(labels),
    ["Negative", "Positive"],
    "text",
    "Toy word pairs",
    vocab=vocab,
)
catalog["sentiment"]["sample"] = "I loved this. It was fast and easy."
(root / "catalog.json").write_text(json.dumps(catalog, indent=2))
