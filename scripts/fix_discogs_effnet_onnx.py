from pathlib import Path

import onnx
from onnx import TensorShapeProto


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "discogs-effnet-bsdynamic-1.onnx"


def set_batch_dim(value_info: onnx.ValueInfoProto) -> None:
    shape = value_info.type.tensor_type.shape
    if shape.dim:
        shape.dim[0].CopyFrom(TensorShapeProto.Dimension(dim_value=1))


def main() -> None:
    model = onnx.load(MODEL_PATH)
    for value_info in [*model.graph.input, *model.graph.output, *model.graph.value_info]:
        set_batch_dim(value_info)
    onnx.checker.check_model(model)
    onnx.save(model, MODEL_PATH)


if __name__ == "__main__":
    main()
