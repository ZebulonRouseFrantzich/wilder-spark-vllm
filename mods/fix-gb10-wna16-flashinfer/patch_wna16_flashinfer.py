#!/usr/bin/env python3
from pathlib import Path

SITE = Path("/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe")
INT_WNA16 = SITE / "oracle/int_wna16.py"
TRTLLM = SITE / "experts/trtllm_mxint4_moe.py"


def ensure_import_os(path: Path) -> None:
    text = path.read_text()
    if "import os\n" in text:
        return
    if "import torch\n" in text:
        text = text.replace("import torch\n", "import os\n\nimport torch\n", 1)
    else:
        text = "import os\n" + text
    path.write_text(text)


def patch_priority_backends() -> None:
    ensure_import_os(INT_WNA16)
    text = INT_WNA16.read_text()
    needle = """def _get_priority_backends() -> list[WNA16MoEBackend]:\n    \"\"\"\n    Get available backends in priority order based on platform and config.\n    \"\"\"\n    if current_platform.is_xpu():\n        return [WNA16MoEBackend.XPU]\n\n    _AVAILABLE_BACKENDS = [\n        WNA16MoEBackend.FLASHINFER_TRTLLM,\n        WNA16MoEBackend.MARLIN,\n        WNA16MoEBackend.BATCHED_MARLIN,\n    ]\n    return _AVAILABLE_BACKENDS\n"""
    replacement = """def _get_priority_backends() -> list[WNA16MoEBackend]:\n    \"\"\"\n    Get available backends in priority order based on platform and config.\n\n    GB10/GX10 diagnostic override:\n    - VLLM_FORCE_WNA16_MOE_BACKEND=FLASHINFER_TRTLLM forces only FlashInfer.\n    - VLLM_DISABLE_WNA16_MARLIN=1 removes MARLIN/BATCHED_MARLIN fallback.\n    This is useful when Marlin PTX is too new for the host driver.\n    \"\"\"\n    if current_platform.is_xpu():\n        return [WNA16MoEBackend.XPU]\n\n    forced_backend = os.getenv(\"VLLM_FORCE_WNA16_MOE_BACKEND\", \"\").upper()\n    if forced_backend:\n        try:\n            return [WNA16MoEBackend[forced_backend]]\n        except KeyError as exc:\n            valid = \", \".join(backend.name for backend in WNA16MoEBackend)\n            raise ValueError(\n                f\"Invalid VLLM_FORCE_WNA16_MOE_BACKEND={forced_backend!r}; \"\n                f\"expected one of: {valid}\"\n            ) from exc\n\n    _AVAILABLE_BACKENDS = [\n        WNA16MoEBackend.FLASHINFER_TRTLLM,\n        WNA16MoEBackend.MARLIN,\n        WNA16MoEBackend.BATCHED_MARLIN,\n    ]\n    if os.getenv(\"VLLM_DISABLE_WNA16_MARLIN\", \"\").lower() in (\n        \"1\",\n        \"true\",\n        \"yes\",\n        \"on\",\n    ):\n        _AVAILABLE_BACKENDS = [\n            backend\n            for backend in _AVAILABLE_BACKENDS\n            if backend\n            not in (WNA16MoEBackend.MARLIN, WNA16MoEBackend.BATCHED_MARLIN)\n        ]\n    return _AVAILABLE_BACKENDS\n"""
    if replacement in text:
        print("[fix-gb10-wna16-flashinfer] int_wna16.py backend priority already patched")
        return
    if needle not in text:
        raise RuntimeError("Could not find _get_priority_backends block in int_wna16.py")
    INT_WNA16.write_text(text.replace(needle, replacement, 1))
    print("[fix-gb10-wna16-flashinfer] patched int_wna16.py backend priority override")


def patch_diagnostic_logging() -> None:
    ensure_import_os(INT_WNA16)
    text = INT_WNA16.read_text()
    marker = "[WNA16 MoE diagnostic] backend=%s experts_cls=%s rejected: %s"
    if marker in text:
        print("[fix-gb10-wna16-flashinfer] int_wna16.py diagnostic logging already patched")
        return

    needle_func = '''    def _return_or_raise(\n        backend: WNA16MoEBackend,\n        config: FusedMoEConfig,\n        weight_key: QuantKey | None,\n        activation_key: QuantKey | None,\n        activation_format: mk.FusedMoEActivationFormat,\n    ) -> tuple[WNA16MoEBackend, type[mk.FusedMoEExperts]]:\n'''
    diag_func = '''    def _diagnostic_log_unsupported(\n        backend: WNA16MoEBackend,\n        k_cls: type[mk.FusedMoEExperts],\n        reason: str | None,\n    ) -> None:\n        if os.getenv("VLLM_DIAG_WNA16_MOE_BACKEND", "").lower() not in (\n            "1",\n            "true",\n            "yes",\n            "on",\n        ):\n            return\n        logger.warning(\n            "[WNA16 MoE diagnostic] backend=%s experts_cls=%s rejected: %s",\n            backend.value,\n            getattr(k_cls, "__name__", str(k_cls)),\n            reason or "no reason reported",\n        )\n        logger.warning(\n            "[WNA16 MoE diagnostic] config: activation=%s, routing_method=%s, "\n            "router_logits_dtype=%s, hidden_dim=%s, is_act_and_mul=%s, "\n            "parallel_config=%s, activation_format=%s, weight_key=%s",\n            getattr(config, "activation", None),\n            getattr(config, "routing_method", None),\n            getattr(config, "router_logits_dtype", None),\n            getattr(config, "hidden_dim", None),\n            getattr(config, "is_act_and_mul", None),\n            getattr(config, "moe_parallel_config", None),\n            activation_format,\n            weight_key,\n        )\n\n'''
    if needle_func not in text:
        raise RuntimeError("Could not find _return_or_raise insertion point in int_wna16.py")
    text = text.replace(needle_func, diag_func + needle_func, 1)

    needle_loop = '''            else:\n                logger.debug_once(_make_log_unsupported(backend, reason), scope="local")\n'''
    repl_loop = '''            else:\n                _diagnostic_log_unsupported(backend, k_cls, reason)\n                logger.debug_once(_make_log_unsupported(backend, reason), scope="local")\n'''
    if needle_loop not in text:
        raise RuntimeError("Could not find unsupported backend logging point in int_wna16.py")
    text = text.replace(needle_loop, repl_loop, 1)

    INT_WNA16.write_text(text)
    print("[fix-gb10-wna16-flashinfer] patched int_wna16.py diagnostic rejection logging")


def patch_flashinfer_device_gate() -> None:
    ensure_import_os(TRTLLM)
    text = TRTLLM.read_text()
    needle = """        p = current_platform\n        return (\n            p.is_cuda()\n            and p.is_device_capability_family(100)\n            and is_flashinfer_mxint4_moe_available()\n        )\n"""
    replacement = """        p = current_platform\n        if os.getenv(\"VLLM_GB10_ALLOW_FLASHINFER_MXINT4\", \"\").lower() in (\n            \"1\",\n            \"true\",\n            \"yes\",\n            \"on\",\n        ):\n            # Diagnostic override for GB10/GX10. Keep the real FlashInfer\n            # availability check; only relax the SM100-family gate so we can\n            # determine whether the installed FlashInfer kernel can run here.\n            return p.is_cuda() and is_flashinfer_mxint4_moe_available()\n        return (\n            p.is_cuda()\n            and p.is_device_capability_family(100)\n            and is_flashinfer_mxint4_moe_available()\n        )\n"""
    if replacement in text:
        print("[fix-gb10-wna16-flashinfer] trtllm_mxint4_moe.py already patched")
        return
    if needle not in text:
        raise RuntimeError("Could not find FlashInfer MxInt4 device gate in trtllm_mxint4_moe.py")
    TRTLLM.write_text(text.replace(needle, replacement, 1))
    print("[fix-gb10-wna16-flashinfer] patched trtllm_mxint4_moe.py GB10 device gate override")


patch_priority_backends()
patch_diagnostic_logging()
patch_flashinfer_device_gate()
