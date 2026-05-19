from pathlib import Path
import sys

import tf2onnx.convert


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
PB_PATH = MODEL_DIR / "approachability_2c-discogs-effnet-1.pb"
ONNX_PATH = MODEL_DIR / "approachability_2c-discogs-effnet-1.onnx"


def main() -> None:
    sys.argv = [
        "tf2onnx.convert",
        "--graphdef",
        str(PB_PATH),
        "--inputs",
        "model/Placeholder:0",
        "--outputs",
        "model/Softmax:0",
        "--opset",
        "13",
        "--output",
        str(ONNX_PATH),
    ]
    tf2onnx.convert.main()


if __name__ == "__main__":
    main()
