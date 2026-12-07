"""Local paths for downloading and serving the public Cardiac Agent VLM."""

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
VLM_REPO = "TaipingQu/BAAI-Cardiac-Agent"
VLM_PREFIX = "VLM"
QWEN_REPO = "Qwen/Qwen3-VL-8B-Instruct"
QWEN_REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
HULU_REPO = "ZJU-AI4H/Hulu-Med-7B"
HULU_REVISION = "258594714a0d3835eb2c9e4cc165a4242e606d71"


def project_path(value):
    return (ROOT / Path(value).expanduser()).resolve()


def weight_root():
    return project_path(os.environ.get("CARDIAC_EXPERT_WEIGHTS_ROOT", "weights"))


def checkpoint_path():
    return project_path(os.environ.get("CARDIAC_VLM_PATH", weight_root() / VLM_PREFIX))


def qwen_path():
    return project_path(os.environ.get("CARDIAC_QWEN_BASE", weight_root() / "qwen3-vl-8b-instruct"))


def encoder_path():
    return project_path(os.environ.get("CARDIAC_HULU_BASE", checkpoint_path() / "hulu-encoder"))


def encoder_source():
    return project_path(os.environ.get("CARDIAC_HULU_SOURCE", encoder_path()))
