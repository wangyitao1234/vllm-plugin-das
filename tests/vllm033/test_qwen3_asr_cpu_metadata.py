# SPDX-License-Identifier: Apache-2.0
"""Compare the host-metadata tower with the unmodified Core forward."""


from unittest.mock import patch

import pytest


def _check_tower(device):
    torch = pytest.importorskip("torch")
    from torch import nn
    from vllm.model_executor.models.qwen3_asr import _get_feat_extract_output_lengths
    from vllm.model_executor.models.qwen3_omni_moe_thinker import (
        Qwen3OmniMoeAudioEncoder,
    )

    from hcu_vllm_das.models.qwen3_asr import HcuQwen3ASRAudioEncoder

    class RecordAttention(nn.Module):
        def forward(self, states, offsets, max_seqlen):
            self.offsets = offsets.clone()
            self.max_seqlen = max_seqlen.clone()
            return states

    # Use the real forwards with small layers and record their attention inputs
    # before invoking any vendor backend.
    tower = HcuQwen3ASRAudioEncoder.__new__(HcuQwen3ASRAudioEncoder)
    nn.Module.__init__(tower)
    tower.n_window = 50
    tower.n_window_infer = 800
    tower.compute_attn_mask_seqlen = lambda offsets: offsets.diff().max()
    tower.conv2d1 = nn.Conv2d(1, 2, 3, 2, padding=1)
    tower.conv2d2 = nn.Conv2d(2, 2, 3, 2, padding=1)
    tower.conv2d3 = nn.Conv2d(2, 2, 3, 2, padding=1)
    tower.conv_out = nn.Linear(2, 4, bias=False)
    tower.positional_embedding = nn.Module()
    tower.positional_embedding.register_buffer(
        "positional_embedding", torch.arange(52).view(13, 4) / 52
    )
    attention = RecordAttention()
    tower.layers = nn.ModuleList([attention])
    tower.ln_post = tower.proj1 = tower.act = tower.proj2 = nn.Identity()
    tower.to(device)

    if device == "cpu":
        # The pinned-memory copy helper can require a device runtime even for
        # CPU targets. Preserve its tensor and device arguments in this check.
        def host_tensor(data, device, dtype=None):
            return torch.as_tensor(data, device=device, dtype=dtype)

        core_module = Qwen3OmniMoeAudioEncoder.__module__
        plugin_module = HcuQwen3ASRAudioEncoder.__module__
        with (
            patch(f"{core_module}.async_tensor_h2d", host_tensor),
            patch(f"{plugin_module}.async_tensor_h2d", host_tensor),
        ):
            _compare_forwards(
                torch, tower, attention, device, _get_feat_extract_output_lengths
            )
    else:
        _compare_forwards(
            torch, tower, attention, device, _get_feat_extract_output_lengths
        )


def _compare_forwards(torch, tower, attention, device, output_lengths):
    from vllm.model_executor.models.qwen3_omni_moe_thinker import (
        Qwen3OmniMoeAudioEncoder,
    )

    # Include a full 100-frame window, a remainder, and unequal audio lengths.
    # Both the single convolution batch and the chunked branch must agree.
    frame_lengths = torch.tensor([17, 100, 203], device="cpu")
    aftercnn = output_lengths(frame_lengths)
    features = torch.linspace(-1, 1, 8 * 320, device=device).view(8, 320)
    with torch.inference_mode():
        for conv_chunksize in (2, 16):
            tower.conv_chunksize = conv_chunksize
            expected = Qwen3OmniMoeAudioEncoder.forward(
                tower, features, frame_lengths.to(device), aftercnn.to(device)
            )
            expected_offsets = attention.offsets
            expected_max = attention.max_seqlen
            actual = tower(features, frame_lengths, aftercnn)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(attention.offsets, expected_offsets)
            torch.testing.assert_close(attention.max_seqlen, expected_max)
            assert actual.shape[0] == sum(aftercnn.tolist())


def test_host_metadata_matches_core_without_device():
    pytest.importorskip("vllm")
    _check_tower("cpu")


@pytest.mark.hcu
def test_host_metadata_matches_core_on_device():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip("requires HCU/ROCm")
    _check_tower("cuda")
