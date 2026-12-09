# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2025 The Qwen team.
# Copyright 2023 The vLLM team.
# Copyright 2022 EleutherAI and the HuggingFace Inc. team.

import torch
from torch import nn
from torch.nn import functional as F
from vllm.model_executor.models.qwen3_asr import (
    Qwen3ASRForConditionalGeneration,
    _get_feat_extract_output_lengths,
)
from vllm.model_executor.models.qwen3_omni_moe_thinker import Qwen3OmniMoeAudioEncoder
from vllm.utils.torch_utils import async_tensor_h2d

from ..hy4_constructor import bind_constructor


class HcuQwen3ASRAudioEncoder(Qwen3OmniMoeAudioEncoder):
    def _convolve(self, features):
        for conv in (self.conv2d1, self.conv2d2, self.conv2d3):
            features = F.gelu(conv(features))
        return features

    def forward(self, input_features, feature_lens, aftercnn_lens):
        if feature_lens.device.type != "cpu" or aftercnn_lens.device.type != "cpu":
            return super().forward(input_features, feature_lens, aftercnn_lens)

        window = self.n_window * 2
        chunk_counts = torch.ceil(feature_lens / window).long()
        chunk_lengths = torch.full(
            (int(chunk_counts.sum()),), window, dtype=torch.long, device="cpu"
        )
        chunk_lengths[chunk_counts.cumsum(0) - 1] = feature_lens % window
        chunk_lengths[chunk_lengths == 0] = window
        chunks = input_features.T.split(chunk_lengths.tolist(), dim=0)
        features = nn.utils.rnn.pad_sequence(chunks, batch_first=True)
        features = features.transpose(1, 2).unsqueeze(1)

        output_lengths = self._get_cnn_output_lengths(chunk_lengths)
        max_output_length = int(output_lengths.max())
        positions = torch.arange(max_output_length, device="cpu")
        valid_mask = positions.unsqueeze(0) < output_lengths.unsqueeze(1)
        # Resolve the gather's output size on the host.
        valid_rows = valid_mask.flatten().nonzero(as_tuple=True)[0]

        if features.size(0) <= self.conv_chunksize:
            embeddings = self._convolve(features)
        else:
            embeddings = torch.cat([
                self._convolve(chunk)
                for chunk in features.split(self.conv_chunksize, dim=0)
            ])
        batch, channels, frequency, time = embeddings.shape
        embeddings = self.conv_out(
            embeddings.permute(0, 3, 1, 2).contiguous().view(
                batch, time, channels * frequency
            )
        )
        position_emb = self.positional_embedding.positional_embedding[:time]
        embeddings = embeddings + position_emb.unsqueeze(0).to(embeddings.dtype)
        row_indices = async_tensor_h2d(valid_rows, device=embeddings.device)
        hidden_states = embeddings.flatten(0, 1).index_select(0, row_indices)

        window_aftercnn = max_output_length * (self.n_window_infer // window)
        chunk_sizes = [0]
        for length in aftercnn_lens.tolist():
            full_chunks, tail = divmod(length, window_aftercnn)
            chunk_sizes.extend([window_aftercnn] * full_chunks)
            if tail:
                chunk_sizes.append(tail)
        cu_seqlens = async_tensor_h2d(
            chunk_sizes, dtype=torch.int32, device=embeddings.device
        ).cumsum(-1, dtype=torch.int32)
        max_seqlen = self.compute_attn_mask_seqlen(cu_seqlens)
        for layer in self.layers:
            hidden_states = layer(hidden_states, cu_seqlens, max_seqlen)
        hidden_states = self.proj1(self.ln_post(hidden_states))
        return self.proj2(self.act(hidden_states))


class HcuQwen3ASRForConditionalGeneration(Qwen3ASRForConditionalGeneration):
    __init__ = bind_constructor(
        Qwen3ASRForConditionalGeneration.__init__,
        {"Qwen3OmniMoeAudioEncoder": HcuQwen3ASRAudioEncoder},
    )

    def _process_audio_input(self, audio_input):
        feature_lens = audio_input["audio_feature_lengths"]
        if feature_lens.device.type != "cpu":
            return super()._process_audio_input(audio_input)

        output_lengths = _get_feat_extract_output_lengths(feature_lens)
        embeddings = self.audio_tower(
            audio_input["input_features"].to(self.audio_tower.dtype),
            feature_lens=feature_lens,
            aftercnn_lens=output_lengths,
        )
        return embeddings.split(output_lengths.tolist())
