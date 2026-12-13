import base64
import io
import re
from functools import lru_cache

import numpy as np
from PIL import Image, ImageOps


@lru_cache(maxsize=2)
def tokenizer(path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(path)


def stack(values):
    if values[0].dtype == np.int64:
        width = max(len(v) for v in values)
        return np.stack([np.pad(v, (0, width - len(v))) for v in values])
    return np.stack(values)


def prepare(model, value):
    shape = model["shape"]
    if isinstance(value, str) and model["task"] == "image":
        if len(value) > 2_000_000:
            raise ValueError("Image exceeds size limit")
        with Image.open(
            io.BytesIO(base64.b64decode(value.split(",")[-1], validate=True)),
            formats=["JPEG", "PNG", "WEBP"],
        ) as im:
            if im.width * im.height > 4_000_000:
                raise ValueError("Image exceeds four megapixels")
            if shape[0] == 1:
                image = ImageOps.fit(
                    im.convert("L"), (shape[2], shape[1]), method=Image.Resampling.LANCZOS
                )
                value = np.asarray(image, dtype="float32")[None] / 255
                if value.mean() > 0.5 and model.get("group") == "digits":
                    value = 1 - value
            else:
                image = ImageOps.fit(im.convert("RGB"), (shape[2], shape[1]))
                value = np.asarray(image, dtype="float32").transpose(2, 0, 1) / 255
                if model.get("group") == "imagenet":
                    value = (value - np.array([0.485, 0.456, 0.406])[:, None, None]) / np.array(
                        [0.229, 0.224, 0.225]
                    )[:, None, None]
    if isinstance(value, str) and model["task"] == "text":
        if len(value) > 1024:
            raise ValueError("Maximum 1024 characters")
        if model.get("tokenizer"):
            ids = tokenizer(model["tokenizer"]).encode(value).ids
            if len(ids) > 128:
                raise ValueError("Maximum sequence length is 128 tokens")
            return np.asarray(ids, dtype=np.int64)
        tokens = set(re.findall("[a-z]+", value.lower()))
        value = [int(t in tokens) for t in model["vocab"]]
        if not any(value):
            raise ValueError("No sentiment words recognized. Try 'great' or 'terrible'.")
    if model.get("tokenizer"):
        ids = np.asarray(value)
        if (
            ids.ndim != 1
            or not 1 <= ids.size <= 128
            or ids.dtype.kind != "i"
            or not ((ids >= 0) & (ids < 30522)).all()
        ):
            raise ValueError("Invalid token IDs")
        return ids.astype(np.int64)
    arr = np.asarray(value, dtype=np.float32)
    if list(arr.shape) != shape or not np.isfinite(arr).all():
        raise ValueError(f"Expected finite float values of shape {shape} without a batch axis")
    return arr


def decode(model, row):
    if model["task"] == "regression" or not model["labels"]:
        return {"values": row.tolist()}
    scores = np.exp(row - row.max())
    scores /= scores.sum()
    return {
        "scores": [
            dict(label=model["labels"][i], score=float(scores[i])) for i in scores.argsort()[::-1][:5]
        ]
    }
