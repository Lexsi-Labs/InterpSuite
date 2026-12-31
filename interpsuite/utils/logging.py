"""
Opt-in diagnostics for InterpSuite.

The library logs through the standard ``logging`` module under the ``interpsuite`` logger (each module uses
``logging.getLogger(__name__)``). Nothing is configured by default: warnings reach stderr the way Python shows any
unhandled warning-level log, and INFO / DEBUG messages (which layers were hooked, what a method is doing) stay
hidden. To see them:

    import interpsuite
    interpsuite.configure_logging("INFO")    # or "DEBUG"

Calling it again changes the level; it never adds a second handler.
"""
import logging
import sys
from typing import Optional, TextIO, Union

_HANDLER_NAME = "interpsuite-configure-logging"
_DEFAULT_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def configure_logging(level: Union[str, int] = "INFO", stream: Optional[TextIO] = None,
                      fmt: str = _DEFAULT_FORMAT) -> logging.Logger:
    """
    Show InterpSuite's log messages at `level` and above ("DEBUG", "INFO", "WARNING", ... or a logging constant).

    Adds one handler to the ``interpsuite`` logger, writing to `stream` (default: stderr), and stops those messages
    from also reaching the root logger, so they are not printed twice. Returns the ``interpsuite`` logger.
    """
    if isinstance(level, str):
        resolved = logging.getLevelName(level.upper())
        if not isinstance(resolved, int):
            raise ValueError(f"unknown logging level {level!r}; use DEBUG, INFO, WARNING, ERROR or CRITICAL")
        level = resolved
    logger = logging.getLogger("interpsuite")
    logger.setLevel(level)
    handler = next((h for h in logger.handlers if getattr(h, "name", None) == _HANDLER_NAME), None)
    if handler is None:
        handler = logging.StreamHandler(stream or sys.stderr)
        handler.set_name(_HANDLER_NAME)
        logger.addHandler(handler)
    elif stream is not None and isinstance(handler, logging.StreamHandler):
        handler.setStream(stream)
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(fmt))
    logger.propagate = False
    return logger
