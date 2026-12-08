"""Tests for the config-pair policy of the oMLX vision autoselect plugin.

Run:  pytest tests/test_policy.py
The plugin only substitutes a model when ``auxiliary.vision.model`` is the ``__loaded__``
sentinel *and* the provider can actually serve a local oMLX id. These tests pin that policy
(and the diagnostics that make a mismatched pair visible) without touching Hermes core.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]

# The plugin is a package Hermes imports as ``omlx_vision_auto``; give the tests the same
# context so the module's relative imports resolve.
_PKG = "omlx_vision_auto_under_test"
if _PKG not in sys.modules:
    _spec = importlib.util.spec_from_file_location(
        _PKG, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules[_PKG] = _mod
    _spec.loader.exec_module(_mod)

plugin = sys.modules[_PKG]
resolver = importlib.import_module(f"{_PKG}.resolver")

SENTINEL = resolver.SENTINEL
_UNSET: Any = object()


def _decide(model, provider, resolved=_UNSET, fallback=_UNSET):
    """Run the policy with stubbed runtime probes (no live oMLX server)."""
    kwargs = {}
    if resolved is not _UNSET:
        kwargs["resolve"] = lambda: resolved
    if fallback is not _UNSET:
        kwargs["fallback"] = lambda: fallback
    return plugin.decide(model, provider, **kwargs)


# ── sentinel + local provider: the working configuration ─────────────────
def test_sentinel_with_omlx_uses_resolved_model():
    value, level, message, key = _decide(SENTINEL, "omlx", resolved="lmstudio--Qwen3.8-27B")
    assert value == "lmstudio--Qwen3.8-27B"
    assert level == "debug" and key is None
    assert "loaded oMLX model" in message


@pytest.mark.parametrize("provider", ["", "omlx", "custom", "llamacpp", "lmstudio"])
def test_sentinel_with_local_providers_substitutes(provider):
    value, _, _, _ = _decide(SENTINEL, provider, resolved="some--vlm")
    assert value == "some--vlm"


def test_sentinel_whitespace_is_tolerated():
    value, _, _, _ = _decide("  __loaded__\n", "omlx", resolved="some--vlm")
    assert value == "some--vlm"


def test_sentinel_without_resolution_falls_back():
    value, level, message, key = _decide(SENTINEL, "omlx", resolved=None, fallback="fallback--vlm")
    assert value == "fallback--vlm"
    assert level == "warning" and key == "fallback"
    assert "no loaded vision model" in message


def test_sentinel_without_resolution_or_fallback_returns_none():
    value, level, message, _ = _decide(SENTINEL, "omlx", resolved=None, fallback=None)
    assert value is None
    assert level == "warning" and "provider default" in message


# ── the two silent breakages ─────────────────────────────────────────────
def test_sentinel_with_cloud_provider_is_an_error_and_leaves_sentinel():
    """A resolved local id sent to a cloud provider would 404 — refuse loudly instead."""
    value, level, message, key = _decide(SENTINEL, "aitunnel", resolved="some--vlm")
    assert value == SENTINEL  # untouched: the failure stays visible in the provider error
    assert level == "error" and key == "provider:aitunnel"
    assert "provider is 'aitunnel'" in message
    assert "auxiliary.vision.provider: omlx" in message


def test_explicit_model_with_omlx_warns_that_autoselect_is_off():
    """The classic breakage: config rewritten from __loaded__ to a concrete id."""
    value, level, message, key = _decide("deepseek-v4.1-flash-1017", "omlx", resolved="some--vlm")
    assert value == "deepseek-v4.1-flash-1017"  # unchanged, plugin stays out of the way
    assert level == "warning" and key == "explicit:deepseek-v4.1-flash-1017"
    assert "inactive" in message and SENTINEL in message


def test_explicit_model_with_cloud_provider_is_silent():
    """An explicit cloud model is a deliberate choice — no noise."""
    value, level, message, key = _decide("deepseek-v4.1-flash-1017", "aitunnel")
    assert (value, level, message, key) == ("deepseek-v4.1-flash-1017", None, None, None)


def test_none_model_with_cloud_provider_is_silent():
    assert _decide(None, "openrouter") == (None, None, None, None)


# ── install wiring ───────────────────────────────────────────────────────
def test_configured_aux_model_is_wrapped_once(monkeypatch):
    """The wrapper is installed on the tool module and announces each state only once."""
    fake_tools = types.ModuleType("tools")
    fake_vision = types.ModuleType("tools.vision_tools")
    fake_vision._configured_aux_model = lambda *a, **k: SENTINEL
    fake_tools.vision_tools = fake_vision  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tools", fake_tools)
    monkeypatch.setitem(sys.modules, "tools.vision_tools", fake_vision)
    monkeypatch.setattr(plugin, "vision_provider", lambda: "aitunnel")

    assert plugin._install() is True
    calls: list = []
    monkeypatch.setattr(plugin.logger, "error", lambda msg: calls.append(msg))

    for _ in range(3):
        assert fake_vision._configured_aux_model({}, {}) == SENTINEL
    assert len(calls) == 1  # logged once, not on every call
    assert fake_vision._omlx_vision_auto_installed is True
    assert plugin._install() is True  # idempotent
