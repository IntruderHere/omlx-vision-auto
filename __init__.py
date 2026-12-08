"""Feed ``auxiliary.vision.model: __loaded__`` with the model oMLX has in memory right now.

Hermes reads the auxiliary vision model from a static config string once per call. This
plugin wraps that single lookup (``tools.vision_tools._configured_aux_model``) and, when the
configured value is the ``__loaded__`` sentinel, substitutes the model that is actually
resident in the local oMLX runtime — preferring a loaded vision model, else the lightest
vision model that still fits the runtime's memory ceiling.

Vision-only by design: other auxiliary tasks (compression, titles) keep their own routing.

The sentinel is only half of the contract. The other half is
``auxiliary.vision.provider: omlx``: a resolved id such as
``lmstudio-community--Qwen3.8-27B-MLX-4bit`` is meaningless to a cloud provider, so a
mismatched pair is reported loudly here instead of surfacing later as an opaque 404.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

from . import resolver

logger = logging.getLogger(__name__)

_PATCH_MARK = "_omlx_vision_auto_installed"

# Providers that can legitimately terminate an oMLX model id. Anything else must not receive one.
_LOCAL_PROVIDERS = frozenset({"", "omlx", "auto", "llamacpp", "ollama", "vllm", "lmstudio", "custom"})


def vision_provider() -> str:
    """``auxiliary.vision.provider`` as configured right now ('' when unset/unreadable)."""
    try:
        from hermes_cli.config import cfg_get, load_config

        value = cfg_get(load_config(), "auxiliary", "vision", "provider", default="")
        return str(value or "").strip().lower()
    except Exception as exc:  # config unreadable: stay silent, the resolver still works
        logger.debug("omlx-vision-auto: cannot read auxiliary.vision.provider (%s)", exc)
        return ""


def decide(
    model,
    provider: str,
    *,
    resolve: Optional[Callable[[], Optional[str]]] = None,
    fallback: Optional[Callable[[], Optional[str]]] = None,
) -> tuple:
    """Pure policy for one aux-vision model lookup.

    Returns ``(model_to_use, level, message, key)``. ``level`` is ``None`` when nothing
    noteworthy happened; ``key`` names the message so it can be logged once per value.
    """
    resolve = resolve or resolver.resolve
    fallback = fallback or resolver.fallback_model

    if not resolver.is_sentinel(model):
        # An explicit model id means auto-selection was opted out of. Say so once per value:
        # the classic breakage is a profile rewritten from ``__loaded__`` to a concrete id,
        # which leaves this plugin silently inert while vision keeps "working" elsewhere.
        if provider == "omlx":
            return (
                model,
                "warning",
                "omlx-vision-auto: inactive — auxiliary.vision.model is %r, not %r, so vision "
                "uses that fixed model instead of the loaded oMLX model (set provider: omlx "
                "and model: %s to re-enable)" % (model, resolver.SENTINEL, resolver.SENTINEL),
                "explicit:%s" % (model,),
            )
        return model, None, None, None

    if provider not in _LOCAL_PROVIDERS:
        return (
            model,
            "error",
            "omlx-vision-auto: auxiliary.vision.model is %r but provider is %r — a local oMLX "
            "model id cannot be served there. Set auxiliary.vision.provider: omlx (or pick an "
            "explicit model for %r). Leaving the sentinel untouched."
            % (resolver.SENTINEL, provider, provider),
            "provider:%s" % (provider,),
        )

    resolved = resolve()
    if resolved:
        return resolved, "debug", "omlx-vision-auto: aux vision → loaded oMLX model %s" % (resolved,), None

    chosen = fallback()
    return (
        chosen,
        "warning",
        "omlx-vision-auto: no loaded vision model available; using %s" % (chosen or "provider default"),
        "fallback",
    )


def _install() -> bool:
    """Wrap the aux-vision model lookup. Idempotent, safe if the module is absent."""
    try:
        from tools import vision_tools
    except Exception as exc:  # tool module not importable in this process
        logger.debug("omlx-vision-auto: vision_tools unavailable (%s)", exc)
        return False

    if getattr(vision_tools, _PATCH_MARK, False):
        return True

    original = vision_tools._configured_aux_model
    announced: set = set()

    def configured_aux_model(sections, env_vars):
        value, level, message, key = decide(original(sections, env_vars), vision_provider())
        if level and key not in announced:
            announced.add(key)
            getattr(logger, level)(message)
        return value

    configured_aux_model.__wrapped__ = original  # type: ignore[attr-defined]
    configured_aux_model.__doc__ = original.__doc__
    vision_tools._configured_aux_model = configured_aux_model
    setattr(vision_tools, _PATCH_MARK, True)
    logger.debug("omlx-vision-auto: aux-vision model lookup wrapped (sentinel %r)", resolver.SENTINEL)
    return True


def register(ctx) -> None:
    _install()
