"""MaleCNS-constrained cube experiments."""
import os
import tempfile

__version__ = "0.1.0"


def _ensure_tempdir() -> None:
    """Allow read-only inference when Windows blocks tempfile probes on import."""
    try:
        tempfile.gettempdir()
    except FileNotFoundError:
        tempfile.tempdir = os.getenv("TEMP") or os.getenv("TMP") or os.getcwd()


_ensure_tempdir()
