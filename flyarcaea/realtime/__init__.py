"""User-facing realtime layer for live Arcaea screen/audio and touch control.

This package intentionally owns orchestration only: it reads the live
transport, perception, and FlyWire runtime packages and never modifies them.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
