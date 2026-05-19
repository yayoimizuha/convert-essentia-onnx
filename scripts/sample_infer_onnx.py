from pathlib import Path

import numpy as np
import onnxruntime as ort


ROOT = Path(__file__).resolve().parents[1]
ONNX_PATH = ROOT / "models" / "approachability_2c-discogs-effnet-1.onnx"
CLASSES = ("not approachable", "approachable")


def main() -> None:
    rng = np.random.default_rng(0)
    discogs_effnet_embedding = rng.normal(size=(1, 1280)).astype(np.float32)

    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    probabilities = session.run([output_name], {input_name: discogs_effnet_embedding})[0][0]

    for label, probability in zip(CLASSES, probabilities):
        print(f"{label}: {probability:.6f}")
    print(f"predicted: {CLASSES[int(np.argmax(probabilities))]}")


if __name__ == "__main__":
    main()
