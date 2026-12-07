"""Serve the Cardiac Agent VLM checkpoint on a CUDA GPU."""

from argparse import ArgumentParser
import base64
from binascii import Error as Base64Error
import io
import json
import os
from threading import Lock

import nibabel as nib
import numpy as np
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel, Field

from .epoch10_runtime.constants import MODALITY_TO_ID
from .epoch10_runtime.settings import checkpoint_path, encoder_path, project_path, qwen_path


class Volume(BaseModel):
    path: str
    modality: str


class Request(BaseModel):
    prompt: str = Field(min_length=1, max_length=50000)
    volumes: list[Volume] = Field(default_factory=list, max_length=6)
    images: list[str] = Field(default_factory=list, max_length=18)
    tokens: int = Field(default=256, ge=1, le=1400)


def input_roots():
    values = os.environ.get("CARDIAC_VLM_INPUT_ROOTS")
    if values:
        return tuple(project_path(path) for path in values.split(os.pathsep) if path)
    return (project_path(os.environ.get("CARDIAC_CACHE_ROOT", "cache")), project_path("demo_data"))


def normalise_plane(plane):
    frame = np.asarray(plane, dtype=np.float32)
    lower, upper = float(np.min(frame)), float(np.max(frame))
    if upper <= lower:
        return np.zeros(frame.shape, dtype=np.uint8)
    return ((frame - lower) / (upper - lower) * 255.0).clip(0, 255).astype(np.uint8)


def frames_for(volume, roots):
    path = project_path(volume.path)
    if not any(path.is_relative_to(root) for root in roots) or not path.name.endswith((".nii", ".nii.gz")):
        raise ValueError("NIfTI image path must be under an allowed input directory.")
    image = nib.load(path)
    shape = image.shape
    if len(shape) not in (3, 4) or max(shape[:2]) > 2048:
        raise ValueError("Expected a 3D or 4D NIfTI with in-plane dimensions no greater than 2048.")

    def indices(count, limit):
        return np.unique(np.linspace(0, count - 1, min(count, limit)).astype(int))

    if len(shape) == 4:
        planes = (image.dataobj[:, :, z, t] for z in indices(shape[2], 3) for t in indices(shape[3], 3))
    else:
        planes = (image.dataobj[:, :, z] for z in indices(shape[2], 9))
    frames = [Image.fromarray(normalise_plane(np.asarray(plane).T)).convert("RGB") for plane in planes]
    return frames, MODALITY_TO_ID[volume.modality]


def expand_image_tokens(text, image_token, grid, merge_size):
    pieces = text.split(image_token)
    if len(pieces) != len(grid) + 1:
        raise ValueError("The number of image placeholders does not match the input.")
    output = [pieces[0]]
    for (time, height, width), piece in zip(grid, pieces[1:]):
        count = time * (height // merge_size) * (width // merge_size)
        output.extend((image_token * count, piece))
    return "".join(output)


class Epoch10Model:
    def __init__(self):
        import torch
        from peft import PeftModel
        from safetensors.torch import load_file
        from transformers import AutoTokenizer

        from .epoch10_runtime.modeling import load_mcr_qwen3vl

        self.torch = torch
        torch.set_num_threads(min(4, torch.get_num_threads()))
        if not torch.cuda.is_available():
            raise RuntimeError("The Cardiac Agent VLM requires a CUDA GPU.")
        self.device = torch.device("cuda:0")
        self.roots = input_roots()
        self.lock = Lock()

        checkpoint = checkpoint_path()
        if not (checkpoint / "mcr_qwen3vl_config.json").is_file():
            raise FileNotFoundError("VLM checkpoint missing. Run python -m serve.epoch10_weights.")
        metadata = json.loads((checkpoint / "mcr_qwen3vl_config.json").read_text())
        if metadata.get("epoch") != 10:
            raise ValueError("Expected the Epoch 10 checkpoint in the VLM folder.")
        self.tokenizer = AutoTokenizer.from_pretrained(qwen_path(), local_files_only=True)
        model = load_mcr_qwen3vl(
            str(qwen_path()), str(encoder_path()), metadata["mcr_checkpoint"],
            torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, attn_implementation="sdpa",
        )
        self.visual = model.model.visual
        missing, unexpected = self.visual.load_state_dict(
            load_file(checkpoint / "projectors.safetensors"), strict=False)
        if unexpected or any("projector" in key for key in missing):
            raise ValueError("VLM projector checkpoint mismatch.")
        _, unexpected = self.visual.encoder.load_state_dict(
            load_file(checkpoint / "vision_top.safetensors"), strict=False)
        if unexpected:
            raise ValueError("VLM vision checkpoint mismatch.")
        self.visual.slice_sampler.load_state_dict(load_file(checkpoint / "sampler.safetensors"), strict=True)
        print("Moving the VLM to CUDA and merging the language adapter.", flush=True)
        model = model.to(self.device)
        self.model = PeftModel.from_pretrained(model, checkpoint / "lora").merge_and_unload().eval()
        self.visual.image_processor.max_tokens = int(metadata["max_visual_tokens"])
        self.visual.freeze_sampler()
        self.visual._mcr_loaded = True
        for field in ("temperature", "top_p", "top_k"):
            setattr(self.model.generation_config, field, None)

    def generate(self, request):
        prepared = [frames_for(volume, self.roots) for volume in request.volumes]
        if request.images:
            frames = []
            for value in request.images:
                with Image.open(io.BytesIO(base64.b64decode(value, validate=True))) as image:
                    frames.append(image.convert("RGB"))
            prepared.append((frames, MODALITY_TO_ID["mr_sa"]))

        torch = self.torch
        with self.lock, torch.inference_mode():
            grid = []
            extra = {}
            merge = self.visual.spatial_merge_size
            if prepared:
                volumes, modalities = zip(*prepared)
                inputs = self.visual.image_processor.preprocess(
                    list(volumes), merge_size=[merge] * len(volumes), return_tensors="pt")
                native_grid = inputs["grid_sizes"].long()
                grid = native_grid.tolist()
                main, deep, sampled = self.visual(
                    inputs["pixel_values"].to(self.device), native_grid.to(self.device),
                    inputs["merge_sizes"].long().to(self.device),
                    torch.tensor(modalities, device=self.device),
                )
                extra = {
                    "image_grid_thw": sampled.grid_sizes,
                    "mcr_main_features": main,
                    "mcr_deepstack_features": deep,
                }
            content = [{"type": "text", "text": request.prompt}]
            content.extend({"type": "image"} for _ in prepared)
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
            prompt = expand_image_tokens(prompt, "<|image_pad|>", grid, merge)
            ids = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(self.device)
            outputs = self.model.generate(
                inputs=ids, attention_mask=torch.ones_like(ids), max_new_tokens=request.tokens,
                do_sample=False, use_cache=True, pad_token_id=self.tokenizer.pad_token_id, **extra,
            )
            return self.tokenizer.decode(outputs[0, ids.shape[1]:], skip_special_tokens=True).strip()


def create_app(model):
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"status": "ok", "checkpoint_epoch": 10}

    @app.post("/generate")
    def generate(request: Request):
        try:
            return {"text": model.generate(request)}
        except (ValueError, OSError, KeyError, Base64Error) as error:
            raise HTTPException(status_code=422, detail="Invalid VLM input.") from error

    return app


def main():
    import uvicorn

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=40000)
    args = parser.parse_args()
    uvicorn.run(create_app(Epoch10Model()), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
