"""Tests for the oMLX vision model autoselect resolver.

Run:  pytest tests/test_resolver.py
The resolver talks to the local oMLX admin API; these tests pin the decision logic and the
credential/plumbing edges without needing a live runtime.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import resolver  # noqa: E402


def _model(mid: str, *, loaded: bool = False, engine: str = "vlm", size: int = 1 << 30,
           accessed: float = 0.0) -> dict:
    return {"id": mid, "loaded": loaded, "engine_type": engine,
            "estimated_size": size, "last_access": accessed}


# ── sentinel ─────────────────────────────────────────────────────────────
@pytest.mark.parametrize("value,expected", [
    ("__loaded__", True), ("  __loaded__\n", True), ("mlx-community--X", False),
    (None, False), ("", False),
])
def test_is_sentinel(value, expected):
    assert resolver.is_sentinel(value) is expected


# ── decision logic ───────────────────────────────────────────────────────
def test_prefers_loaded_vision_model():
    models = [_model("big", size=30 << 30),
              _model("loaded-a", loaded=True, size=16 << 30, accessed=5),
              _model("loaded-b", loaded=True, size=8 << 30, accessed=9)]
    picked, reason = resolver._decide(models)
    assert picked == "loaded-b" and reason == "loaded vision model"


def test_ignores_loaded_text_only_model():
    models = [_model("text", loaded=True, engine="batched"),
              _model("vlm", loaded=False, size=2 << 30)]
    picked, _ = resolver._decide(models)
    assert picked == "vlm"


def test_lightest_vision_model_when_nothing_loaded(monkeypatch):
    monkeypatch.setattr(resolver, "_origin", lambda: None)
    models = [_model("heavy", size=30 << 30), _model("light", size=3 << 30),
              _model("text", engine="batched", size=1 << 30)]
    picked, reason = resolver._decide(models)
    assert picked == "light"
    assert "lightest" in reason


def test_respects_free_memory_when_reported(monkeypatch):
    monkeypatch.setattr(resolver, "_origin", lambda: "http://127.0.0.1:1")
    monkeypatch.setattr(resolver, "_candidate_keys", lambda: ["k"])
    monkeypatch.setattr(resolver, "_vision_ceiling", lambda base: 40 << 30)

    def fake_get_json(url, key):
        assert url.endswith("/health")
        return {"engine_pool": {"current_model_memory": (40 << 30) - (4 << 30)}}

    monkeypatch.setattr(resolver, "_get_json", fake_get_json)
    models = [_model("huge", size=30 << 30), _model("small", size=2 << 30)]
    picked, reason = resolver._decide(models)
    assert picked == "small" and "fits free memory" in reason


def test_no_vision_model_is_reported():
    models = [_model("text", engine="batched"), _model("text2", engine="batched")]
    picked, reason = resolver._decide(models)
    assert picked is None and "no vision-capable" in reason


# ── credentials ──────────────────────────────────────────────────────────
def test_env_file_key_comes_before_process_env(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("OTHER=1\nHERMES_OMLX_LOCAL_API_KEY=fresh-key\n", encoding="utf-8")
    monkeypatch.setattr(resolver, "_home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_OMLX_LOCAL_API_KEY", "stale-key")
    keys = resolver._candidate_keys()
    assert keys[0] == "fresh-key"
    assert "stale-key" in keys


def test_env_file_value_is_unquoted(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text('HERMES_OMLX_LOCAL_API_KEY="quoted-key"\n', encoding="utf-8")
    monkeypatch.setattr(resolver, "_home", lambda: tmp_path)
    monkeypatch.delenv("HERMES_OMLX_LOCAL_API_KEY", raising=False)
    assert resolver._candidate_keys()[0] == "quoted-key"


def test_origin_strips_v1(monkeypatch):
    monkeypatch.setattr(resolver, "_base_url", lambda: "http://127.0.0.1:49775/v1")
    assert resolver._origin() == "http://127.0.0.1:49775"
    monkeypatch.setattr(resolver, "_base_url", lambda: None)
    assert resolver._origin() is None


def test_base_url_read_from_server_state(tmp_path, monkeypatch):
    state = tmp_path / "plugin-data" / "omlx" / "server.json"
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps({"base_url": "http://127.0.0.1:40000/v1"}), encoding="utf-8")
    monkeypatch.setattr(resolver, "_home", lambda: tmp_path)
    assert resolver._base_url() == "http://127.0.0.1:40000/v1"


def test_base_url_missing_state(tmp_path, monkeypatch):
    monkeypatch.setattr(resolver, "_home", lambda: tmp_path)
    assert resolver._base_url() is None


# ── resolution + cache ───────────────────────────────────────────────────
def test_resolve_caches_success(monkeypatch):
    calls = []

    def fake_inventory():
        calls.append(1)
        return [_model("loaded", loaded=True)], ""

    monkeypatch.setattr(resolver, "_inventory", fake_inventory)
    monkeypatch.setattr(resolver, "_cache", {"expires": 0.0, "value": None, "reason": "cold"})
    assert resolver.resolve() == "loaded"
    assert resolver.resolve() == "loaded"
    assert len(calls) == 1


def test_resolve_propagates_unreachable_reason(monkeypatch):
    monkeypatch.setattr(resolver, "_inventory", lambda: (None, "oMLX admin API unreachable (down)"))
    monkeypatch.setattr(resolver, "_cache", {"expires": 0.0, "value": None, "reason": "cold"})
    why: list = []
    assert resolver.resolve(why) is None
    assert "unreachable" in why[0]
