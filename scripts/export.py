"""Optional trusted weight downloads. Run offline from the API process."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from engine.runtime import inspect

ROOT = Path("models")


class SentimentEncoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, tokens):
        mask = (tokens != 0).long()
        return self.model(input_ids=tokens, attention_mask=mask).logits


def export(name):
    torch.set_num_threads(2)
    x = torch.rand(1, 3, 224, 224)
    axes = {0: "batch"}
    input_name = "pixels"
    if name == "distilbert":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        repo = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
        tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=False)
        tok.backend_tokenizer.save(str(ROOT / "tokenizer.json"))
        model = SentimentEncoder(
            AutoModelForSequenceClassification.from_pretrained(
                repo, use_safetensors=True, attn_implementation="eager", trust_remote_code=False
            )
        )
        input_name = "tokens"
        x = tok("This was a fantastic film", return_tensors="pt").input_ids
        axes[1] = "sequence"
        meta = dict(
            architecture="DistilBERT SST-2",
            task="text",
            sample="I enjoyed this film.",
            labels=["Negative", "Positive"],
            dataset="SST-2",
            tokenizer="models/tokenizer.json",
        )
    else:
        from torchvision import models

        build, weights, title = {
            "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1, "ResNet-18"),
            "mobilenet": (
                models.mobilenet_v3_small,
                models.MobileNet_V3_Small_Weights.IMAGENET1K_V1,
                "MobileNetV3 Small",
            ),
        }[name]
        model = build(weights=weights)
        meta = dict(
            architecture=title,
            task="image",
            sample=None,
            labels=weights.meta["categories"],
            dataset="ImageNet-1K",
            group="imagenet",
        )
    dest = ROOT / f"{name}.onnx"
    torch.onnx.export(
        model.eval(),
        (x,),
        str(dest),
        input_names=[input_name],
        output_names=["logits"],
        dynamic_axes={input_name: axes, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    inspect(dest.read_bytes(), True)
    (ROOT / f"{name}.extra.json").write_text(
        json.dumps({name: dict(**meta, precision="FP32", quality=None)})
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["mobilenet", "resnet18", "distilbert"])
    export(parser.parse_args().name)
