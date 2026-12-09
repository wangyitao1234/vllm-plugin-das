# SPDX-License-Identifier: Apache-2.0
"""Publish the optional Qwen3-ASR audio tower through the Adapter."""

from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec
from packaging.version import Version

from .version import TARGET_VLLM_RELEASE

ENTRY = "das_hcu_qwen3_asr_cpu_metadata"
CAPABILITY = "qwen3-asr-cpu-metadata"
ARCH = "Qwen3ASRForConditionalGeneration"
CORE_MODEL = ("vllm.model_executor.models.qwen3_asr", ARCH)
PLUGIN_MODEL = (
    "hcu_vllm_das.models.qwen3_asr",
    "HcuQwen3ASRForConditionalGeneration",
)
_publication = None


def _owner(entry):
    return getattr(entry, "module_name", None), getattr(entry, "class_name", None)


def check_health():
    if _publication is None:
        return
    registry, entry = _publication
    if registry.models.get(ARCH) is not entry or _owner(entry) != PLUGIN_MODEL:
        raise ExtensionCommitError("Qwen3-ASR model registration changed owner")


def activate(context):
    global _publication
    if (
        ENTRY not in context.requested_extensions
        and CAPABILITY not in context.requested_capabilities
    ):
        return

    version = Version(context.vllm_version)
    if version.epoch != 0 or version.release != TARGET_VLLM_RELEASE:
        raise RuntimeError("Qwen3-ASR CPU metadata requires vLLM 0.33.0")

    if _publication is not None:
        check_health()
        return

    from vllm.model_executor.models.registry import ModelRegistry

    if _owner(ModelRegistry.models.get(ARCH)) != CORE_MODEL:
        raise RuntimeError("Qwen3-ASR requires the Core model registry entry")

    # Load and validate the constructor binding before changing the registry.
    from .models.qwen3_asr import HcuQwen3ASRForConditionalGeneration

    target = (
        f"{HcuQwen3ASRForConditionalGeneration.__module__}:"
        f"{HcuQwen3ASRForConditionalGeneration.__name__}"
    )
    try:
        ModelRegistry.register_model(ARCH, target)
        _publication = ModelRegistry, ModelRegistry.models[ARCH]
        check_health()
    except Exception as error:
        raise ExtensionCommitError("Qwen3-ASR model registration failed") from error


def extension_spec():
    return ExtensionSpec(
        name="das-hcu-qwen3-asr-cpu-metadata",
        api_version=1,
        priority=71,
        capabilities=frozenset({CAPABILITY}),
        activate=activate,
        check_health=check_health,
    )
