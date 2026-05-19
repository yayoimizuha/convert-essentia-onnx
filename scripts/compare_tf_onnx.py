from pathlib import Path

import numpy as np
import onnxruntime as ort
import tensorflow as tf


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
PB_PATH = MODEL_DIR / "approachability_2c-discogs-effnet-1.pb"
ONNX_PATH = MODEL_DIR / "approachability_2c-discogs-effnet-1.onnx"


def run_tensorflow(inputs: np.ndarray) -> np.ndarray:
    graph_def = tf.compat.v1.GraphDef()
    graph_def.ParseFromString(PB_PATH.read_bytes())

    with tf.Graph().as_default() as graph:
        tf.import_graph_def(graph_def, name="")
        input_tensor = graph.get_tensor_by_name("model/Placeholder:0")
        output_tensor = graph.get_tensor_by_name("model/Softmax:0")
        with tf.compat.v1.Session(graph=graph) as session:
            return session.run(output_tensor, {input_tensor: inputs})


def run_onnx(inputs: np.ndarray) -> np.ndarray:
    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    return session.run([output_name], {input_name: inputs})[0]


def main() -> None:
    rng = np.random.default_rng(42)
    inputs = rng.normal(size=(4, 1280)).astype(np.float32)

    tf_output = run_tensorflow(inputs)
    onnx_output = run_onnx(inputs)
    max_abs_diff = np.max(np.abs(tf_output - onnx_output))

    print(f"tensorflow shape: {tf_output.shape}")
    print(f"onnx shape: {onnx_output.shape}")
    print(f"max abs diff: {max_abs_diff:.10f}")


if __name__ == "__main__":
    main()
