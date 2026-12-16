"""PointWorld DP3+ local-relative action-chunk policy with closed-loop DAgger."""
import sys
import types

try:
    import fcntl  # noqa: F401
except ImportError:
    # Provide a minimal cross-platform stub on Windows so unit tests and modules
    # that import fcntl for single-instance Linux file locking can load cleanly.
    _fcntl_stub = types.ModuleType("fcntl")
    _fcntl_stub.LOCK_EX = 2
    _fcntl_stub.LOCK_NB = 4
    _fcntl_stub.LOCK_UN = 8
    _fcntl_stub.flock = lambda *args, **kwargs: None
    sys.modules.setdefault("fcntl", _fcntl_stub)
