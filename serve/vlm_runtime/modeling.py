"""Qwen3-VL language model wired to the frozen MCR-CLIP visual tower."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

import torch
import torch.nn as nn
from transformers.cache_utils import Cache
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLCausalLMOutputWithPast,
    Qwen3VLForConditionalGeneration,
    Qwen3VLModel,
    Qwen3VLModelOutputWithPast,
    Qwen3VLPreTrainedModel,
    Qwen3VLTextModel,
)

from .vision import MCRVisionTower


@dataclass
class PreparedMCRInputs:
    input_ids: torch.LongTensor
    attention_mask: torch.Tensor
    labels: Optional[torch.LongTensor]
    image_grid_thw: torch.LongTensor
    main_features: torch.Tensor
    deepstack_features: list[torch.Tensor]


class MCRQwen3VLModel(Qwen3VLPreTrainedModel):
    """The native Qwen3-VL text decoder with an MCR visual front end."""

    def __init__(self, config) -> None:
        super().__init__(config)
        if not hasattr(config, "mcr_vision_tower"):
            raise ValueError("config.mcr_vision_tower is required")
        self.visual = MCRVisionTower(
            config.mcr_vision_tower,
            config.text_config.hidden_size,
            config.vision_config.deepstack_visual_indexes,
        )
        self.language_model = Qwen3VLTextModel._from_config(config.text_config)
        self.rope_deltas = None
        self.post_init()

    get_rope_index = Qwen3VLModel.get_rope_index

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    def get_decoder(self):
        return self.language_model

    def set_decoder(self, decoder):
        self.language_model = decoder

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        mcr_main_features: Optional[torch.Tensor] = None,
        mcr_deepstack_features: Optional[list[torch.Tensor]] = None,
        **kwargs,
    ) -> Qwen3VLModelOutputWithPast:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        visual_pos_masks = None
        if mcr_main_features is not None:
            if input_ids is None:
                raise ValueError("input_ids are required when inserting MCR visual features")
            image_mask = input_ids.eq(self.config.image_token_id)
            expected = int(image_mask.sum().item())
            if expected != mcr_main_features.shape[0]:
                raise ValueError(
                    f"Image placeholder/features mismatch: {expected} != {mcr_main_features.shape[0]}"
                )
            visual_pos_masks = image_mask
            values = mcr_main_features.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask[..., None], values)
            if mcr_deepstack_features is None:
                raise ValueError("DeepStack features are missing")
            mcr_deepstack_features = [
                value.to(inputs_embeds.device, inputs_embeds.dtype)
                for value in mcr_deepstack_features
            ]

        if position_ids is None:
            attention_tensor = (
                attention_mask
                if not isinstance(attention_mask, dict)
                else attention_mask["full_attention"]
            )
            prefill = (
                (cache_position is not None and cache_position[0] == 0)
                or past_key_values is None
                or past_key_values.get_seq_length() == 0
            )
            if prefill or self.rope_deltas is None:
                position_ids, self.rope_deltas = self.get_rope_index(
                    input_ids,
                    image_grid_thw,
                    None,
                    attention_mask=attention_tensor,
                )
            else:
                batch_size, seq_length = inputs_embeds.shape[:2]
                delta = (cache_position[0] + self.rope_deltas).to(inputs_embeds.device)
                position_ids = torch.arange(seq_length, device=inputs_embeds.device)
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
                position_ids = position_ids.add(delta).unsqueeze(0).expand(3, -1, -1)

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=mcr_deepstack_features,
            **kwargs,
        )
        return Qwen3VLModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            rope_deltas=self.rope_deltas,
        )


class MCRQwen3VLForConditionalGeneration(Qwen3VLForConditionalGeneration):
    """Drop-in causal LM that samples NIfTI slices before visual encoding."""

    _keys_to_ignore_on_load_unexpected = [r"model\.visual\."]

    def __init__(self, config) -> None:
        Qwen3VLPreTrainedModel.__init__(self, config)
        self.model = MCRQwen3VLModel(config)
        self.lm_head = nn.Linear(
            config.text_config.hidden_size, config.text_config.vocab_size, bias=False
        )
        self.post_init()

    @staticmethod
    def _compress_placeholders(
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.LongTensor],
        image_token_id: int,
        candidate_grids: torch.LongTensor,
        merge_sizes: torch.LongTensor,
        selected_indices: list[torch.Tensor],
        pad_token_id: int,
    ) -> tuple[torch.LongTensor, torch.Tensor, Optional[torch.LongTensor]]:
        """Remove unselected per-frame image placeholders and repad the batch."""
        volume_index = 0
        rows: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        label_rows: list[torch.Tensor] = []
        for batch_index in range(input_ids.shape[0]):
            active = attention_mask[batch_index].bool()
            ids = input_ids[batch_index][active]
            labs = labels[batch_index][active] if labels is not None else None
            keep = torch.ones(ids.shape[0], dtype=torch.bool, device=ids.device)
            positions = ids.eq(image_token_id).nonzero(as_tuple=False).flatten()
            cursor = 0
            while cursor < positions.numel():
                start = int(positions[cursor])
                end_cursor = cursor + 1
                while (
                    end_cursor < positions.numel()
                    and int(positions[end_cursor]) == int(positions[end_cursor - 1]) + 1
                ):
                    end_cursor += 1
                stop = int(positions[end_cursor - 1]) + 1
                if volume_index >= candidate_grids.shape[0]:
                    raise ValueError("More image placeholder segments than NIfTI volumes")
                t, h, w = (int(x) for x in candidate_grids[volume_index].tolist())
                merge = int(merge_sizes[volume_index])
                per_frame = (h // merge) * (w // merge)
                if stop - start != t * per_frame:
                    raise ValueError(
                        f"Volume {volume_index} placeholder length {stop-start}; "
                        f"expected {t*per_frame} from grid {(t,h,w)}"
                    )
                segment_keep = torch.zeros(stop - start, dtype=torch.bool, device=ids.device)
                indices = selected_indices[volume_index].to(ids.device)
                for frame_index in indices.tolist():
                    left = int(frame_index) * per_frame
                    segment_keep[left : left + per_frame] = True
                keep[start:stop] = segment_keep
                volume_index += 1
                cursor = end_cursor
            rows.append(ids[keep])
            masks.append(torch.ones(int(keep.sum()), dtype=attention_mask.dtype, device=ids.device))
            if labs is not None:
                label_rows.append(labs[keep])
        if volume_index != candidate_grids.shape[0]:
            raise ValueError(
                f"Consumed {volume_index}/{candidate_grids.shape[0]} NIfTI placeholder segments"
            )
        max_length = max(row.shape[0] for row in rows)
        padded_ids = input_ids.new_full((len(rows), max_length), pad_token_id)
        padded_mask = attention_mask.new_zeros((len(rows), max_length))
        padded_labels = labels.new_full((len(rows), max_length), -100) if labels is not None else None
        for index, row in enumerate(rows):
            length = row.shape[0]
            padded_ids[index, :length] = row
            padded_mask[index, :length] = masks[index]
            if padded_labels is not None:
                padded_labels[index, :length] = label_rows[index]
        return padded_ids, padded_mask, padded_labels

    def prepare_mcr_inputs(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.LongTensor],
        pixel_values: torch.Tensor,
        image_grid_thw: torch.LongTensor,
        merge_sizes: torch.LongTensor,
        modality_ids: torch.LongTensor,
    ) -> PreparedMCRInputs:
        main, deepstack, sampled = self.model.visual(
            pixel_values, image_grid_thw, merge_sizes, modality_ids
        )
        ids, mask, new_labels = self._compress_placeholders(
            input_ids,
            attention_mask,
            labels,
            self.config.image_token_id,
            image_grid_thw,
            merge_sizes,
            sampled.selected_indices,
            self.config.pad_token_id
            if self.config.pad_token_id is not None
            else self.config.text_config.pad_token_id,
        )
        limit = int(getattr(self.config, "mcr_max_context_length", 32768))
        if ids.shape[1] > limit:
            raise ValueError(
                f"Sampled multimodal sequence has {ids.shape[1]} tokens, above {limit}. "
                "Reduce image_processor.max_tokens or the text length."
            )
        return PreparedMCRInputs(
            input_ids=ids,
            attention_mask=mask,
            labels=new_labels,
            image_grid_thw=sampled.grid_sizes,
            main_features=main,
            deepstack_features=deepstack,
        )

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        merge_sizes: Optional[torch.LongTensor] = None,
        modality_ids: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        mcr_main_features: Optional[torch.Tensor] = None,
        mcr_deepstack_features: Optional[list[torch.Tensor]] = None,
        **kwargs,
    ) -> Qwen3VLCausalLMOutputWithPast:
        if pixel_values is not None and pixel_values.numel() > 0:
            if any(value is None for value in (input_ids, attention_mask, image_grid_thw, merge_sizes, modality_ids)):
                raise ValueError("All MCR multimodal inputs are required")
            if position_ids is not None:
                raise ValueError("position_ids must be recomputed after slice sampling")
            prepared = self.prepare_mcr_inputs(
                input_ids,
                attention_mask,
                labels,
                pixel_values,
                image_grid_thw,
                merge_sizes,
                modality_ids,
            )
            input_ids = prepared.input_ids
            attention_mask = prepared.attention_mask
            labels = prepared.labels
            image_grid_thw = prepared.image_grid_thw
            mcr_main_features = prepared.main_features
            mcr_deepstack_features = prepared.deepstack_features
            if cache_position is not None:
                cache_position = torch.arange(input_ids.shape[1], device=input_ids.device)

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            image_grid_thw=image_grid_thw,
            cache_position=cache_position,
            mcr_main_features=mcr_main_features,
            mcr_deepstack_features=mcr_deepstack_features,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, indices, :])
        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size
            )
        return Qwen3VLCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            rope_deltas=outputs.rope_deltas,
        )

    def generate(self, inputs=None, generation_config=None, **kwargs):
        """Compress candidates before GenerationMixin creates its cache bookkeeping."""
        input_ids = inputs if inputs is not None else kwargs.pop("input_ids", None)
        pixel_values = kwargs.get("pixel_values")
        if pixel_values is not None and pixel_values.numel() > 0:
            prepared = self.prepare_mcr_inputs(
                input_ids,
                kwargs["attention_mask"],
                None,
                pixel_values,
                kwargs["image_grid_thw"],
                kwargs["merge_sizes"],
                kwargs["modality_ids"],
            )
            input_ids = prepared.input_ids
            kwargs["attention_mask"] = prepared.attention_mask
            kwargs["image_grid_thw"] = prepared.image_grid_thw
            kwargs["mcr_main_features"] = prepared.main_features
            kwargs["mcr_deepstack_features"] = prepared.deepstack_features
            kwargs["pixel_values"] = None
        return super().generate(inputs=input_ids, generation_config=generation_config, **kwargs)

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        mcr_main_features=None,
        mcr_deepstack_features=None,
        image_grid_thw=None,
        **kwargs,
    ):
        model_inputs = super().prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            position_ids=position_ids,
            use_cache=use_cache,
            image_grid_thw=image_grid_thw,
            **kwargs,
        )
        model_inputs["position_ids"] = None
        if cache_position[0] == 0:
            model_inputs["mcr_main_features"] = mcr_main_features
            model_inputs["mcr_deepstack_features"] = mcr_deepstack_features
        else:
            model_inputs["mcr_main_features"] = None
            model_inputs["mcr_deepstack_features"] = None
            model_inputs["image_grid_thw"] = None
        return model_inputs


def load_mcr_qwen3vl(
    qwen_model_path: str,
    mcr_vision_tower: str,
    mcr_checkpoint: str,
    **from_pretrained_kwargs,
) -> MCRQwen3VLForConditionalGeneration:
    """Load Qwen language weights, then strictly load only MCR vision+sampler weights."""
    from transformers import AutoConfig, AutoTokenizer

    config = AutoConfig.from_pretrained(qwen_model_path)
    if config.pad_token_id is None:
        tokenizer = AutoTokenizer.from_pretrained(qwen_model_path)
        config.pad_token_id = tokenizer.pad_token_id
        config.text_config.pad_token_id = tokenizer.pad_token_id
    config.mcr_vision_tower = mcr_vision_tower
    config.mcr_checkpoint = mcr_checkpoint
    config.mcr_max_context_length = getattr(config, "mcr_max_context_length", 32768)
    model = MCRQwen3VLForConditionalGeneration.from_pretrained(
        qwen_model_path, config=config, **from_pretrained_kwargs
    )
    counts = model.model.visual.load_mcr_checkpoint(mcr_checkpoint)
    if counts != {"vision_encoder": 436, "vision_slice_sampler": 0}:
        raise RuntimeError(f"Unexpected MCR component counts: {counts}")
    return model
