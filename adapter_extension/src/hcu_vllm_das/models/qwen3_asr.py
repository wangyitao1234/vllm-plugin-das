# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2025 The Qwen team.
# Copyright 2023 The vLLM team.
# Copyright 2022 EleutherAI and the HuggingFace Inc. team.
"""Qwen3-ASR audio tower with host-resident shape metadata."""

import torch
from torch import nn
from torch.nn import functional as F
from vllm.model_executor.models.qwen2_5_omni_thinker import Qwen2_5OmniAudioFeatureInputs
from vllm.model_executor.models.qwen3_asr import (
    Qwen3ASRForConditionalGeneration,
    _get_feat_extract_output_lengths,
)
from vllm.model_executor.models.qwen3_omni_moe_thinker import Qwen3OmniMoeAudioEncoder
from vllm.utils.torch_utils import async_tensor_h2d

from ..hy4_constructor import bind_constructor


class HcuQwen3ASRAudioEncoder(Qwen3OmniMoeAudioEncoder):
    # Based on Core v0.33.0 Qwen3OmniMoeAudioEncoder.forward. Keep the
    # convolutions, attention inputs, and projection order aligned with Core.
    def forward(
        self,
        input_features: torch.Tensor,
        feature_lens: torch.Tensor,
        aftercnn_lens: torch.Tensor,
    ) -> torch.Tensor:
        if feature_lens.device.type != "cpu" or aftercnn_lens.device.type != "cpu":
            return super().forward(input_features, feature_lens, aftercnn_lens)

        # All shape metadata in this path is already on the host.
        chunk_num = torch.ceil(feature_lens / (self.n_window * 2)).long()

        chunk_lengths = torch.full(
            (int(chunk_num.sum()),),
            self.n_window * 2,
            dtype=torch.long,
            device="cpu",
        )
        tail_chunk_index = F.pad(chunk_num, (1, 0), value=-1).cumsum(0)[1:]
        chunk_lengths[tail_chunk_index] = feature_lens % (self.n_window * 2)
        chunk_lengths[chunk_lengths == 0] = self.n_window * 2

        # Split input features into chunks and pad
        chunk_list = input_features.T.split(chunk_lengths.tolist(), dim=0)
        padded_feature = nn.utils.rnn.pad_sequence(
            chunk_list, batch_first=True
        ).transpose(1, 2)

        # Compute feature lengths after CNN
        feature_lens_after_cnn = self._get_cnn_output_lengths(chunk_lengths)
        max_len_after_cnn = int(feature_lens_after_cnn.max())
        indices = torch.arange(max_len_after_cnn, device="cpu")
        valid_mask = indices.unsqueeze(0) < feature_lens_after_cnn.unsqueeze(1)
        valid_rows = valid_mask.flatten().nonzero(as_tuple=True)[0]

        # Add channel dimension for conv2d
        padded_feature = padded_feature.unsqueeze(1)

        # Apply convolutional layers (chunk if needed to avoid OOM)
        if padded_feature.size(0) <= self.conv_chunksize:
            # Fast path: no chunking needed
            padded_embed = F.gelu(self.conv2d1(padded_feature))
            padded_embed = F.gelu(self.conv2d2(padded_embed))
            padded_embed = F.gelu(self.conv2d3(padded_embed))
        else:
            # Chunked processing to avoid OOM
            padded_embeds = []
            for chunk in padded_feature.split(self.conv_chunksize, dim=0):
                padded_embed = F.gelu(self.conv2d1(chunk))
                padded_embed = F.gelu(self.conv2d2(padded_embed))
                padded_embed = F.gelu(self.conv2d3(padded_embed))
                padded_embeds.append(padded_embed)
            padded_embed = torch.cat(padded_embeds, dim=0)

        # (batch, channels, freq, time) -> (batch, time, channels*freq)
        b, c, f, t = padded_embed.size()
        padded_embed = self.conv_out(
            padded_embed.permute(0, 3, 1, 2).contiguous().view(b, t, c * f)
        )

        # Add positional embedding
        positional_embedding = (
            self.positional_embedding.positional_embedding[: padded_embed.shape[1], :]
            .unsqueeze(0)
            .to(padded_embed.dtype)
        )
        padded_embed = padded_embed + positional_embedding

        # The row count is known on the host before launching the device gather.
        row_indices = async_tensor_h2d(valid_rows, device=padded_embed.device)
        hidden_states = padded_embed.flatten(0, 1).index_select(0, row_indices)

        # Compute cumulative sequence lengths for chunked attention.
        cu_chunk_lens = [0]
        window_aftercnn = max_len_after_cnn * (
            self.n_window_infer // (self.n_window * 2)
        )
        for cnn_len in aftercnn_lens.tolist():
            num_full_chunks = cnn_len // window_aftercnn
            remainder = cnn_len % window_aftercnn
            cu_chunk_lens.extend([window_aftercnn] * num_full_chunks)
            if remainder:
                cu_chunk_lens.append(remainder)
        cu_seqlens = async_tensor_h2d(
            cu_chunk_lens, dtype=torch.int32, device=padded_embed.device
        ).cumsum(-1, dtype=torch.int32)

        max_seqlen = self.compute_attn_mask_seqlen(cu_seqlens)

        # Apply transformer layers
        for encoder_layer in self.layers:
            hidden_states = encoder_layer(
                hidden_states,
                cu_seqlens,
                max_seqlen,
            )

        # Apply output layers
        hidden_states = self.ln_post(hidden_states)
        hidden_states = self.proj1(hidden_states)
        hidden_states = self.act(hidden_states)
        hidden_states = self.proj2(hidden_states)

        return hidden_states


class HcuQwen3ASRForConditionalGeneration(Qwen3ASRForConditionalGeneration):
    # Reuse Core initialization and its tower/model marking contexts.
    __init__ = bind_constructor(
        Qwen3ASRForConditionalGeneration.__init__,
        {"Qwen3OmniMoeAudioEncoder": HcuQwen3ASRAudioEncoder},
    )

    def _process_audio_input(
        self, audio_input: Qwen2_5OmniAudioFeatureInputs
    ) -> tuple[torch.Tensor, ...]:
        audio_feature_lengths = audio_input["audio_feature_lengths"]
        if audio_feature_lengths.device.type != "cpu":
            return super()._process_audio_input(audio_input)

        audio_output_lengths = _get_feat_extract_output_lengths(audio_feature_lengths)
        audio_features = self.audio_tower(
            audio_input["input_features"].to(self.audio_tower.dtype),
            feature_lens=audio_feature_lengths,
            aftercnn_lens=audio_output_lengths,
        )
        return audio_features.split(audio_output_lengths.tolist())
