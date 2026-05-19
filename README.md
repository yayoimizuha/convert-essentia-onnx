# Essentia TensorFlow to ONNX

This repository converts one of Essentia's TensorFlow frozen models to ONNX and
includes a minimal ONNX Runtime inference sample.

## Converted model

- Source model: `approachability_2c-discogs-effnet-1.pb`
- Source metadata: `approachability_2c-discogs-effnet-1.json`
- Output model: `models/approachability_2c-discogs-effnet-1.onnx`
- Task: 2-class approachability classifier
- Input tensor: `model/Placeholder:0`, shape `[batch, 1280]`
- Output tensor: `model/Softmax:0`, shape `[batch, 2]`
- Output labels: `["not approachable", "approachable"]`
- Original TensorFlow framework version in metadata: `2.8.0`

The model is a lightweight classification head that expects Discogs EffNet
embeddings from Essentia's `TensorflowPredictEffnetDiscogs` pipeline.

Source URLs:

- https://essentia.upf.edu/models/classification-heads/approachability/approachability_2c-discogs-effnet-1.pb
- https://essentia.upf.edu/models/classification-heads/approachability/approachability_2c-discogs-effnet-1.json

The binary model files are tracked with Git LFS.

## Setup

```bash
uv sync
```

Python is constrained to `>=3.10,<3.12` because this conversion path uses
TensorFlow 2.15 and `tf2onnx`.

## Recreate the ONNX file

```bash
uv run python scripts/convert_approachability_to_onnx.py
```

Equivalent raw conversion command:

```bash
uv run python -m tf2onnx.convert \
  --graphdef models/approachability_2c-discogs-effnet-1.pb \
  --inputs model/Placeholder:0 \
  --outputs model/Softmax:0 \
  --opset 13 \
  --output models/approachability_2c-discogs-effnet-1.onnx
```

## Run the ONNX sample

```bash
uv run python scripts/sample_infer_onnx.py
```

The sample uses a deterministic dummy 1280-dimensional embedding. In a real
Essentia pipeline, replace it with the output from `discogs-effnet-bs64-1.pb`.

Example output:

```text
not approachable: 0.406649
approachable: 0.593351
predicted: approachable
```

## Verify conversion accuracy

```bash
uv run python scripts/compare_tf_onnx.py
```

Current verification result:

```text
tensorflow shape: (4, 2)
onnx shape: (4, 2)
max abs diff: 0.0000001192
```

## Files

- `models/approachability_2c-discogs-effnet-1.pb`: original Essentia frozen TensorFlow graph
- `models/approachability_2c-discogs-effnet-1.json`: original Essentia metadata
- `models/approachability_2c-discogs-effnet-1.onnx`: converted ONNX model
- `scripts/convert_approachability_to_onnx.py`: reproducible conversion script
- `scripts/sample_infer_onnx.py`: minimal ONNX Runtime inference sample
- `scripts/compare_tf_onnx.py`: TensorFlow vs ONNX numerical comparison

## Notes

This repository only converts and demonstrates the classification head. It does
not include the upstream Discogs EffNet embedding model. For real audio input,
generate a 1280-dimensional Discogs EffNet embedding first, then feed that
embedding to the ONNX model in this repository.
