"""Pick the oMLX model that is loaded right now, for auxiliary vision calls.

Why this exists: Hermes resolves ``auxiliary.vision.model`` once per call from a static
config value. A managed local runtime (oMLX) keeps exactly one big model resident, so a
static choice either fights with the chat model for memory (507 "cannot load") or forces a
full reload. Setting ``auxiliary.vision.model: __loaded__`` hands the choice to this
resolver, which asks the running oMLX server what is loaded and only picks a vision model.

Contract used by ``tools.vision_tools``: the resolved value is a served model id string.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SENTINEL = "__loaded__"
_CACHE_TTL_OK = 10.0      # seconds a successful "which model is loaded" answer stays valid
_CACHE_TTL_FAIL = 5.0     # seconds a failed probe stays failed (don't hammer a dead server)
_TIMEOUT = 3.0

_cache: dict[str, Any] = {"expires": 0.0, "value": None, "reason": "cold"}
_http_proxy_bypass = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def is_sentinel(model: Any) -> bool:
    return isinstance(model, str) and model.strip() == SENTINEL


# ── oMLX runtime facts ────────────────────────────────────────────────────
def _home() -> Path:
    try:
        from hermes_constants import get_hermes_home
        return Path(get_hermes_home())
    except Exception:
        return Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes")


def _base_url() -> str | None:
    """Serve URL of the managed oMLX runtime, from the state the runtime itself wrote."""
    state = _home() / "plugin-data" / "omlx" / "server.json"
    try:
        data = json.loads(state.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    url = data.get("base_url")
    return url.rstrip("/") if isinstance(url, str) and url else None


def _origin() -> str | None:
    """Runtime origin without the ``/v1`` suffix — the admin API lives beside it."""
    base = _base_url()
    if not base:
        return None
    return base[:-3].rstrip("/") if base.endswith("/v1") else base


def _candidate_keys() -> list[str]:
    """Candidate local API keys, most trustworthy first.

    ``.env`` before ``os.environ``: a long-running gateway can hold a stale key in its
    environment after the runtime rotates it, and the stale one is exactly what produces a
    401 from the local server.
    """
    keys: list[str] = []
    env_file = _home() / ".env"
    try:
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("HERMES_OMLX_LOCAL_API_KEY="):
                value = line.split("=", 1)[1].strip().strip('"').strip("'")
                if value:
                    keys.append(value)
                break
    except OSError:
        pass
    env = os.environ.get("HERMES_OMLX_LOCAL_API_KEY")
    if env:
        keys.append(env.strip())
    try:  # the runtime's own view (profile-scoped), when the plugin is importable
        from agent.secret_scope import get_secret
        scoped = get_secret("HERMES_OMLX_LOCAL_API_KEY")
        if scoped:
            keys.append(scoped)
    except Exception:
        pass
    seen: set[str] = set()
    return [k for k in keys if not (k in seen or seen.add(k))]


def _get_json(url: str, key: str) -> Any:
    request = urllib.request.Request(url, headers={"Authorization": "Bearer " + key})
    with _http_proxy_bypass.open(request, timeout=_TIMEOUT) as response:
        return json.loads(response.read().decode("utf-8"))


def _models_with_key(base: str, key: str) -> list[dict] | None:
    """Model inventory from the runtime's admin API (carries ``loaded`` and ``engine_type``)."""
    try:
        payload = _get_json(base + "/admin/api/models", key)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            return None
        raise
    models = payload.get("models") if isinstance(payload, dict) else payload
    return models if isinstance(models, list) else None


def _inventory() -> tuple[list[dict] | None, str]:
    base = _origin()
    if not base:
        return None, "oMLX runtime state not found (server.json missing)"
    keys = _candidate_keys()
    if not keys:
        return None, "no local API key available"
    last = "unknown error"
    for key in keys:
        try:
            models = _models_with_key(base, key)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            return None, f"oMLX admin API unreachable ({exc})"
        if models is not None:
            return models, ""
        last = "server rejected every known local API key (401/403)"
    return None, last


def _is_vision(model: dict) -> bool:
    return str(model.get("engine_type") or model.get("model_type") or "").lower() == "vlm"


def _size(model: dict) -> int:
    try:
        return int(model.get("estimated_size") or model.get("actual_size") or 0)
    except (TypeError, ValueError):
        return 0


def _vision_ceiling(base: str) -> int | None:
    """Dynamic memory ceiling the runtime would allow for one more model load, if reported."""
    try:
        health = _get_json(base + "/health", (_candidate_keys() or [""])[0])
        pool = health.get("engine_pool") or {}
        ceiling = int(pool.get("final_ceiling") or 0)
        return ceiling or None
    except Exception:
        return None


def _decide(models: list[dict]) -> tuple[str | None, str]:
    vision = [m for m in models if _is_vision(m) and m.get("id")]
    if not vision:
        return None, "no vision-capable model in the oMLX library"
    loaded = [m for m in vision if m.get("loaded")]
    if loaded:
        loaded.sort(key=lambda m: m.get("last_access") or 0, reverse=True)
        return str(loaded[0]["id"]), "loaded vision model"
    # Nothing vision-capable is resident: prefer the lightest one so it still fits next to
    # whatever the chat model is holding.
    base = _origin()
    free = None
    if base:
        ceiling = _vision_ceiling(base)
        try:
            health = _get_json(base + "/health", (_candidate_keys() or [""])[0])
            used = int((health.get("engine_pool") or {}).get("current_model_memory") or 0)
        except Exception:
            used = 0
        if ceiling and used:
            free = max(ceiling - used, 0)
    vision.sort(key=_size)
    if free is not None:
        for model in vision:
            if _size(model) and _size(model) <= free:
                return str(model["id"]), "lightest vision model that fits free memory"
    return str(vision[0]["id"]), "lightest available vision model"


def resolve(reason_out: list | None = None) -> str | None:
    """Serve id of the model aux vision should use, or None when nothing can be decided."""
    now = time.monotonic()
    if _cache["expires"] > now:
        if reason_out is not None:
            reason_out.append(_cache["reason"])
        return _cache["value"]

    models, error = _inventory()
    value, reason = (None, error) if models is None else _decide(models)
    _cache.update(
        value=value,
        reason=reason,
        expires=now + (_CACHE_TTL_OK if value else _CACHE_TTL_FAIL),
    )
    if value:
        logger.debug("omlx-vision-auto: %s → %s", reason, value)
    if reason_out is not None:
        reason_out.append(reason)
    return value


def fallback_model() -> str | None:
    """Static fallback when the resolver cannot decide (configurable, else None)."""
    try:
        from hermes_cli.config import load_config
        config = load_config()
        value = ((config.get("auxiliary") or {}).get("vision") or {}).get("fallback_model")
        if isinstance(value, str) and value.strip():
            return value.strip()
    except Exception:
        pass
    return None


if __name__ == "__main__":  # manual probe: python3 resolver.py
    why: list = []
    picked = resolve(why)
    print("base_url:", _base_url(), "| origin:", _origin())
    print("keys known:", len(_candidate_keys()))
    print("decision:", picked, "|", why[0] if why else "")
    for model in (_inventory()[0] or []):
        print(f"  {'*' if model.get('loaded') else ' '} {model.get('id')}  "
              f"[{model.get('engine_type') or model.get('model_type')}] "
              f"{round(_size(model) / 2**30, 1)} GB")