"""Feed ``auxiliary.vision.model: __loaded__`` with the model oMLX has in memory right now.

Hermes reads the auxiliary vision model from a static config string once per call. This
plugin wraps that single lookup (``tools.vision_tools._configured_aux_model``) and, when the
configured value is the ``__loaded__`` sentinel, substitutes the model that is actually
resident in the local oMLX runtime — preferring a loaded vision model, else the lightest
vision model that still fits the runtime's memory ceiling.

Vision-only by design: other auxiliary tasks (compression, titles) keep their own routing.
"""

from __future__ import annotations

import logging

from . import resolver

logger = logging.getLogger(__name__)

_PATCH_MARK = "_omlx_vision_auto_installed"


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

    def configured_aux_model(sections, env_vars):
        model = original(sections, env_vars)
        if not resolver.is_sentinel(model):
            return model
        resolved = resolver.resolve()
        if resolved:
            return resolved
        fallback = resolver.fallback_model()
        logger.warning("omlx-vision-auto: no loaded vision model available; using %s", fallback or "provider default")
        return fallback

    configured_aux_model.__wrapped__ = original  # type: ignore[attr-defined]
    configured_aux_model.__doc__ = original.__doc__
    vision_tools._configured_aux_model = configured_aux_model
    setattr(vision_tools, _PATCH_MARK, True)
    logger.debug("omlx-vision-auto: aux-vision model lookup wrapped (sentinel %r)", resolver.SENTINEL)
    return True


def register(ctx) -> None:
    _install()
