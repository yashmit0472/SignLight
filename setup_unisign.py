"""Download and verify the public assets used by Signlight's Uni-Sign engine."""

import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

from signlight import RAW, write_json
from unisign import ASSETS, READY


MODEL_SOURCE = "https://huggingface.co/ZechengLi19/Uni-Sign/resolve/eab251b7fe7e8521afc0e67be98add670ea40a0d"
GRAPH_SOURCE = "https://raw.githubusercontent.com/ZechengLi19/Uni-Sign/eed438bcb49e30405cd6ccdfcccca330c134e830"
MT5_SOURCE = "https://huggingface.co/google/mt5-base/resolve/2eb15465c5dd7f72a8f7984306ad05ebc3dd1e1f"
POSE_SOURCE = "https://download.openmmlab.com/mmpose/v1/projects"
DATA_SOURCE = "https://huggingface.co/datasets/aipieces/How2Sign/resolve/1231830fc1e8d77555a245ca22353b144e168111"

MODEL_SHA = "1bfd5f3312f04e4736f0a52f4ef9535916e6de9676a2a0d00c708748683fb00d"
ASSET_FILES = (
    ("how2sign.pth", f"{MODEL_SOURCE}/how2sign_pose_only_slt.pth", MODEL_SHA),
    ("config.json", f"{MT5_SOURCE}/config.json", "7ce360bdccf5b665dbb8c32f6912f1d8fd394aa553c133863283a16503d6d550"),
    ("spiece.model", f"{MT5_SOURCE}/spiece.model", "ef78f86560d809067d12bac6c09f19a462cb3af3f54d2b8acbba26e1433125d6"),
    ("tokenizer_config.json", f"{MT5_SOURCE}/tokenizer_config.json", "3be4bbd24c65845b1dc86186f3c7d1d61ac2e29154cb0d71133753562f8d1959"),
    ("special_tokens_map.json", f"{MT5_SOURCE}/special_tokens_map.json", "09059cedc26bc46bc09a52f05b92d4922e11917e87f3b92059bb1a63a59ab2c4"),
    ("stgcn_layers/__init__.py", f"{GRAPH_SOURCE}/stgcn_layers/__init__.py", "a559e0c42b8c1bf6d129d92d841e5e9ec10452d67f3d2bc4f3fcfb870be6f54b"),
    ("stgcn_layers/gcn_utils.py", f"{GRAPH_SOURCE}/stgcn_layers/gcn_utils.py", "e459226ea042b7b7a0ab0ce8c9a5256ff455655802958e9ea6a0e93004f78c8c"),
    ("stgcn_layers/stgcn_block.py", f"{GRAPH_SOURCE}/stgcn_layers/stgcn_block.py", "86d5da3b3b78276056cb5b84658120eaca71c2c851ab04688c4164c725192b63"),
)
ONNX_FILES = (
    ("detector.onnx", f"{POSE_SOURCE}/rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip",
     "ceb11c07298f95c50d7c5abeb906d03340c85f23aa79e3e66966e7fb6c307250"),
    ("pose-compact.onnx", f"{POSE_SOURCE}/rtmposev1/onnx_sdk/rtmpose-m_simcc-ucoco_dw-ucoco_270e-256x192-c8b76419_20230728.zip",
     "94ca58fa2d6c4530b6957ac9548084ebc2fa27ed71e4e01f0b73844306ed01a6"),
)
TEST_FILES = (
    ("labels.csv", f"{DATA_SOURCE}/how2sign_test.csv", "ecc73526d01bfc56839c1ad09f804d1aa21c2616b42cffc066d03d01d67afc3e"),
    ("003.zip", f"{DATA_SOURCE}/test_rgb_front_clips/shard_003_012.zip", "f7cb8d67b3e8ef8bd25be7691fa47e053711d09585ca0a1eea4198120d11677d"),
    ("009.zip", f"{DATA_SOURCE}/test_rgb_front_clips/shard_009_012.zip", "78fdf8d22006e77d14a71a0866a7178a324432f94f35e08ceb95b6198e5bc1ef"),
)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def asset(destination, url, expected, archived=False):
    if destination.is_file() and sha256(destination) == expected:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        payload = Path(directory) / "download"
        print(f"Downloading {destination.name}", flush=True)
        request = Request(url, headers={"User-Agent": "Signlight/1.0"})
        with urlopen(request, timeout=90) as response, payload.open("wb") as output:
            shutil.copyfileobj(response, output, 1024 * 1024)
        if archived:
            with ZipFile(payload) as package:
                member, = (name for name in package.namelist() if Path(name).name == "end2end.onnx")
                extracted = payload.with_name("model.onnx")
                with package.open(member) as source, extracted.open("wb") as output:
                    shutil.copyfileobj(source, output)
                payload = extracted
        if sha256(payload) != expected:
            raise ValueError(f"Checksum mismatch for {destination.name}")
        payload.replace(destination)


def setup(test_data):
    for name, url, expected in ASSET_FILES:
        asset(ASSETS / name, url, expected)
    for name, url, expected in ONNX_FILES:
        asset(ASSETS / name, url, expected, archived=True)
    if test_data:
        for name, url, expected in TEST_FILES:
            asset(RAW / "unisign-test" / name, url, expected)
    write_json(READY, {"checkpoint_sha256": MODEL_SHA, "engine": "Uni-Sign How2Sign pose-only"})
    print("Uni-Sign assets are ready.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-data", action="store_true", help="Include held-out RGB clips for the local benchmark")
    setup(parser.parse_args().test_data)
