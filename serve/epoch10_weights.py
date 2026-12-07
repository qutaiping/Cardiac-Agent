"""Download the VLM checkpoint and public base weights under the repository."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open

from .epoch10_runtime.settings import (
    HULU_REPO, HULU_REVISION, QWEN_REPO, QWEN_REVISION, VLM_PREFIX, VLM_REPO,
    checkpoint_path, encoder_path, encoder_source, qwen_path, weight_root,
)

ENCODER_FILES = (
    "configuration_hulumed_encoder.py",
    "image_processing_hulumed.py",
    "modeling_hulumed_encoder.py",
)
EXPERT_PATTERNS = ["cine_seg_*/*.pth", "lge_seg_*/*.pth", "diagnosis_*/*.pth"]


def prepare_encoder(checkpoint, target, source):
    published = checkpoint / "hulu-encoder"
    target.mkdir(parents=True, exist_ok=True)
    source.mkdir(parents=True, exist_ok=True)
    if published != target:
        for name in ("config.json", "preprocessor_config.json", "model.safetensors"):
            copyfile(published / name, target / name)

    weight_file = target / "model.safetensors"
    digest = sha256()
    with weight_file.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    expected = (published / "SHA256SUMS").read_text().split()[0]
    if digest.hexdigest() != expected:
        raise ValueError("Hulu-Med base encoder checksum mismatch.")
    with safe_open(weight_file, framework="pt", device="cpu") as handle:
        if len(handle.keys()) != 436:
            raise ValueError("Expected the checkpoint's 436 Hulu-Med base encoder tensors.")

    for name in ENCODER_FILES:
        upstream = Path(hf_hub_download(HULU_REPO, name, revision=HULU_REVISION))
        if name != "modeling_hulumed_encoder.py":
            copyfile(upstream, source / name)
            continue
        code = upstream.read_text()
        # The upstream file loads an optional CUDA extension at import time.
        # This runtime uses SDPA on all supported CUDA builds.
        block = ("if is_flash_attn_2_available():\n"
                 "    from flash_attn import flash_attn_varlen_func\n"
                 "else:\n"
                 "    flash_attn_varlen_func = None\n")
        if code.count(block) != 1:
            raise ValueError("Unexpected Hulu-Med encoder source for the pinned revision.")
        (source / name).write_text(code.replace(block, "flash_attn_varlen_func = None\n"))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--with-experts", action="store_true", help="Download the segmentation and classification weights.")
    args = parser.parse_args()

    target = checkpoint_path()
    if target.name != VLM_PREFIX:
        parser.error("Use a checkpoint directory named VLM for the published download layout.")
    snapshot_download(VLM_REPO, local_dir=target.parent, allow_patterns=f"{VLM_PREFIX}/*")
    snapshot_download(QWEN_REPO, revision=QWEN_REVISION, local_dir=qwen_path(),
                      allow_patterns=["*.json", "*.safetensors", "merges.txt", "tokenizer.model"])
    prepare_encoder(target, encoder_path(), encoder_source())
    if args.with_experts:
        snapshot_download(VLM_REPO, local_dir=weight_root(), allow_patterns=EXPERT_PATTERNS)
    print(f"VLM ready at {target}")


if __name__ == "__main__":
    main()
