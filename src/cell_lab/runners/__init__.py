"""Backends that turn a prompt into a completion.

``local`` is the model on this machine, ``remote`` an HTTPS server holding it.
``build_runner`` picks between them.
"""

from .base import Completion, Runner
from .factory import ALL_BACKENDS, ConfigError, build_runner, describe_config, resolve_mode
from .fake import FakeRunner

__all__ = [
    "ALL_BACKENDS",
    "Completion",
    "ConfigError",
    "FakeRunner",
    "Runner",
    "build_runner",
    "describe_config",
    "resolve_mode",
]
