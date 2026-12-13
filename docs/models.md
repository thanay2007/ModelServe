# Model compatibility

The six bundled models are built with `uv run --extra cpu --extra export python -m scripts.train`. This overwrites files under `models/`. Use a fresh data directory when replacing bundled artifacts. The API refuses to silently substitute a new file for a persisted checksum.

## Upload contract

- One embedded ONNX graph, up to 16 MiB and 256 nodes. The graph must pass the ONNX checker, restricted [operator allowlist](../engine/runtime.py), session construction, shape checks, numerical checks and controlled warm-up.
- Exactly one float32 input shaped `[N,F]` or `[N,C,H,W]`, and one float32 output shaped `[N,K]`. Positive, fixed feature dimensions. Up to 200,000 input values per example and 4,096 output values.
- N must be dynamic or 1. A fixed batch of one forces individual execution. Rows must be independent. The inspection probes provide evidence on a few inputs and cannot prove this for every possible graph.
- Images use channel-first grayscale or RGB scaled to [0,1]. For other normalization provide a preprocessed tensor. Text adapters belong to the curated catalogue only.
- Supply one comma-separated class name per output logit. Without labels, the API returns raw output values. Do not supply labels for already normalized probabilities.
- Uploaded models are CPU-only and have no independently measured quality. Upload requires administrator access. Local development enables it, private hosting requires `UPLOADS=on`, and public demo mode forbids it.

A compatible export from ModelLite or another tool can be described by [this manifest](../models/manifest.example.json). Send its file, name, task and labels as multipart fields. The API infers tensor names, actual dimensions and SHA-256 from the bytes. It does not accept a client-supplied accuracy claim.

## Pretrained extensions

Run only the exports you need. The weights are downloaded by torchvision or Hugging Face and have their own terms. Exporting DistilBERT requires a larger memory budget. Keep `--extra export` enabled for its tokenizer.

```sh
uv run --extra cpu --extra export python -m scripts.export resnet18
uv run --extra cpu --extra export python -m scripts.export mobilenet
uv run --extra cpu --extra export python -m scripts.export distilbert
```

For DistilBERT increase the session budget to 1,600 MB in Scheduler settings if resident memory demands it. Set `EXTRA_MODELS=on` and start the API with a dedicated `MODEL_DATA` directory. Keep the same extra models enabled for that registry. The generated ONNX files and manifests are local and excluded from Git and the default container build. Example in PowerShell follows.

```powershell
$env:EXTRA_MODELS = "on"
$env:MODEL_DATA = ".data/pretrained"
uv run --extra cpu --extra export uvicorn backend.app.main:app --port 8000
```

The vision adapters resize and crop to 224 × 224 and normalize RGB using ImageNet channel statistics. Optional ImageNet weights have no local validation accuracy, so requests with a quality floor cannot select them. Use the playground to submit a photo and allow a few seconds for the cold load. The encoder adapter groups sequences in buckets of 16 tokens, pads only to the longest sequence in each batch and derives an attention mask from nonzero token IDs. The limit is 128 tokens including special tokens.

## Data provenance

[UCI Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) and [UCI Iris](https://archive.ics.uci.edu/dataset/53/iris) are accessed through scikit-learn. The digit models use normalized intensities on an 8 × 8 grid. The training script uses stratified 80/20 splits with seed 42. The sentiment examples are synthetic word pairs built from a short vocabulary. Vocabulary overlap makes them unsuitable for reporting real-world sentiment accuracy. Regression features and targets are synthetic.
