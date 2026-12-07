"""MCR-CLIP visual backbone with sampler and Qwen3-VL DeepStack adapters."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.utils import is_flash_attn_2_available

from .sampler import SamplerOutput
from .settings import encoder_source
from .uniform_sampler import UniformSliceSampler


def _load_encoder_classes():
    """Load the legacy encoder files without importing Hulu-Med's old LLM stack."""
    source = encoder_source()
    if not source.is_dir():
        raise FileNotFoundError(
            f"Hulu-Med encoder source not found: {source}; run python -m serve.epoch10_weights"
        )

    # transformers 4.57 moved this typing alias. The legacy processor uses it
    # only in annotations, so providing the current ImageInput alias is safe.
    import transformers.image_utils as image_utils

    if not hasattr(image_utils, "VideoInput"):
        image_utils.VideoInput = image_utils.ImageInput

    def load(name: str, filename: str):
        spec = importlib.util.spec_from_file_location(name, source / filename)
        if spec is None or spec.loader is None:
            raise ImportError(source / filename)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    image_module = load("mcr_legacy_image_processing", "image_processing_hulumed.py")
    model_module = load("mcr_legacy_modeling", "modeling_hulumed_encoder.py")

    # The legacy SDPA path materializes a [total_patches, total_patches]
    # block mask. Process each packed frame independently instead: this is
    # mathematically identical and keeps memory/time linear in frame count.
    def packed_sdpa_forward(self, hidden_states, cu_seqlens, rotary_pos_emb=None):
        sequence_length = hidden_states.shape[0]
        queries = self.q_proj(hidden_states).view(sequence_length, self.num_heads, self.head_dim)
        keys = self.k_proj(hidden_states).view(sequence_length, self.num_heads, self.head_dim)
        values = self.v_proj(hidden_states).view(sequence_length, self.num_heads, self.head_dim)
        queries = model_module.apply_rotary_pos_emb_vision(
            queries.unsqueeze(0), rotary_pos_emb
        ).squeeze(0)
        keys = model_module.apply_rotary_pos_emb_vision(
            keys.unsqueeze(0), rotary_pos_emb
        ).squeeze(0)
        chunks = []
        boundaries = cu_seqlens.detach().cpu().tolist()
        for start, stop in zip(boundaries[:-1], boundaries[1:]):
            query = queries[start:stop].transpose(0, 1)
            key = keys[start:stop].transpose(0, 1)
            value = values[start:stop].transpose(0, 1)
            attended = F.scaled_dot_product_attention(
                query, key, value, dropout_p=0.0, is_causal=False
            )
            chunks.append(attended.transpose(0, 1))
        return self.out_proj(torch.cat(chunks, dim=0).reshape(sequence_length, -1))

    model_module.VisionSdpaAttention.forward = packed_sdpa_forward
    return image_module.HulumedImageProcessor, model_module.HulumedVisionEncoderModel


class VisualProjector(nn.Module):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, output_dim),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.layers(hidden_states)


class MCRVisionTower(nn.Module):
    """Patch-token visual tower; contrastive pooling heads are intentionally absent."""

    spatial_merge_size = 2

    def __init__(
        self,
        vision_tower: str,
        language_hidden_size: int,
        deepstack_indexes: Iterable[int] = (8, 16, 24),
        attn_implementation: str | None = None,
    ) -> None:
        super().__init__()
        HulumedImageProcessor, HulumedVisionEncoderModel = _load_encoder_classes()
        self.vision_tower_path = str(vision_tower)
        self.deepstack_indexes = tuple(int(index) for index in deepstack_indexes)
        if attn_implementation is None:
            attn_implementation = (
                "flash_attention_2" if is_flash_attn_2_available() else "sdpa"
            )
        self.attn_implementation = attn_implementation
        self.encoder = HulumedVisionEncoderModel.from_pretrained(
            self.vision_tower_path,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_implementation,
        )
        self.image_processor = HulumedImageProcessor.from_pretrained(self.vision_tower_path)
        hidden_size = int(self.encoder.config.hidden_size)
        self.slice_sampler = UniformSliceSampler()
        self.main_projector = VisualProjector(hidden_size, language_hidden_size)
        self.deepstack_projectors = nn.ModuleList(
            VisualProjector(hidden_size, language_hidden_size)
            for _ in self.deepstack_indexes
        )
        self.main_projector.to(dtype=self.dtype)
        self.deepstack_projectors.to(dtype=self.dtype)
        self._mcr_loaded = False
        self.freeze_sampler()

    @property
    def dtype(self):
        return next(self.encoder.parameters()).dtype

    def freeze_sampler(self) -> None:
        self.slice_sampler.requires_grad_(False)
        self.slice_sampler.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.slice_sampler.eval()
        return self

    @staticmethod
    def _strict_component_load(module: nn.Module, state: dict[str, torch.Tensor], prefix: str) -> int:
        selected = {key[len(prefix) :]: value for key, value in state.items() if key.startswith(prefix)}
        target = module.state_dict()
        missing_source = sorted(set(target) - set(selected))
        extra_source = sorted(set(selected) - set(target))
        mismatched = sorted(
            key
            for key in set(target) & set(selected)
            if tuple(target[key].shape) != tuple(selected[key].shape)
        )
        if missing_source or extra_source or mismatched:
            raise RuntimeError(
                f"Strict MCR load failed for {prefix}: missing={missing_source[:8]}, "
                f"extra={extra_source[:8]}, mismatched={mismatched[:8]}"
            )
        module.load_state_dict(selected, strict=True)
        return len(selected)

    def load_mcr_checkpoint(self, checkpoint_path: str) -> dict[str, int]:
        if checkpoint_path != "hulumed-original":
            raise ValueError("This variant requires hulumed-original, never an MCR checkpoint")
        from safetensors.torch import load_file
        state = load_file(str(Path(self.vision_tower_path) / "model.safetensors"))
        self.encoder.load_state_dict(state, strict=True)
        self.freeze_sampler()
        self._mcr_loaded = True
        print(f"Strictly restored ORIGINAL Hulu-Med encoder: {len(state)} tensors; uniform sampler", flush=True)
        return {"vision_encoder": len(state), "vision_slice_sampler": 0}

    @staticmethod
    def _merge_spatial(
        hidden_states: torch.Tensor,
        grid_sizes: torch.Tensor,
        merge_sizes: torch.Tensor,
    ) -> torch.Tensor:
        chunks = hidden_states.split(grid_sizes.prod(dim=1).tolist(), dim=0)
        outputs: list[torch.Tensor] = []
        for chunk, grid, merge in zip(chunks, grid_sizes, merge_sizes):
            t, h, w = (int(value) for value in grid.tolist())
            merge_size = int(merge)
            channels = chunk.shape[-1]
            chunk = (
                chunk.view(
                    t,
                    h // merge_size,
                    w // merge_size,
                    merge_size,
                    merge_size,
                    channels,
                )
                .mean(dim=(3, 4))
                .reshape(-1, channels)
            )
            outputs.append(chunk)
        return torch.cat(outputs, dim=0)

    def _encode_with_intermediates(
        self,
        pixel_values: torch.Tensor,
        grid_sizes: torch.Tensor,
        merge_sizes: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        hidden_states = self.encoder.embeddings(pixel_values.to(self.dtype))
        transformer = self.encoder.encoder
        rotary = transformer.rot_pos_emb(grid_sizes, merge_sizes)
        cu_seqlens = torch.repeat_interleave(
            grid_sizes[:, 1] * grid_sizes[:, 2], grid_sizes[:, 0]
        ).cumsum(dim=0, dtype=torch.int32)
        cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)
        captures: list[torch.Tensor] = []
        for layer_index, block in enumerate(transformer.layers):
            trainable_block = any(parameter.requires_grad for parameter in block.parameters())
            if self.training and trainable_block and not hidden_states.requires_grad:
                # Reentrant checkpointing needs a grad-requiring input. Start the
                # graph at the first trainable layer, keeping earlier layers frozen.
                hidden_states = hidden_states.detach().requires_grad_(True)
            if (transformer.gradient_checkpointing and self.training
                    and (trainable_block or hidden_states.requires_grad)):
                hidden_states = transformer._gradient_checkpointing_func(
                    block.__call__, hidden_states, cu_seqlens, rotary
                )
            else:
                hidden_states = block(
                    hidden_states,
                    cu_seqlens=cu_seqlens,
                    rotary_pos_emb=rotary,
                )
            if layer_index in self.deepstack_indexes:
                captures.append(hidden_states)
        if len(captures) != len(self.deepstack_indexes):
            raise RuntimeError(
                f"Expected {len(self.deepstack_indexes)} DeepStack captures, got {len(captures)}"
            )
        final = self.encoder.post_layernorm(hidden_states)
        return final, captures

    def forward(
        self,
        pixel_values: torch.Tensor,
        grid_sizes: torch.Tensor,
        merge_sizes: torch.Tensor,
        modality_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor], SamplerOutput]:
        if not self._mcr_loaded:
            raise RuntimeError("MCR checkpoint has not been loaded")
        sampled = self.slice_sampler(pixel_values, grid_sizes, merge_sizes, modality_ids)
        final, intermediates = self._encode_with_intermediates(
            sampled.pixel_values, sampled.grid_sizes, merge_sizes
        )
        main = self.main_projector(
            self._merge_spatial(final, sampled.grid_sizes, merge_sizes)
        )
        deepstack = [
            projector(self._merge_spatial(hidden, sampled.grid_sizes, merge_sizes))
            for projector, hidden in zip(self.deepstack_projectors, intermediates)
        ]
        expected = int(sampled.sample_lengths.sum().item())
        if main.shape[0] != expected or any(hidden.shape[0] != expected for hidden in deepstack):
            raise RuntimeError(
                f"Visual token mismatch after projection: expected={expected}, main={main.shape[0]}, "
                f"deepstack={[hidden.shape[0] for hidden in deepstack]}"
            )
        return main, deepstack, sampled
