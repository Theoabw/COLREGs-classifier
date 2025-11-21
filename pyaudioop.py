"""
Compatibility shim for pydub on Python 3.13+ where stdlib `audioop` was removed.

It tries to import either `audioop` (available when installing audioop-lts)
or `audioop_lts`, then re-exports its symbols under the name `pyaudioop`.
"""

try:
    import audioop as _audioop  # Provided by audioop-lts on Python 3.13+
except Exception:
    try:
        import audioop_lts as _audioop  # Fallback module name
    except Exception as exc:  # pragma: no cover - defensive
        raise ImportError(
            "pyaudioop requires `audioop-lts` on Python 3.13+. "
            "Install it via `pip install audioop-lts`."
        ) from exc

# Re-export everything non-private
for _name in dir(_audioop):
    if not _name.startswith("_"):
        globals()[_name] = getattr(_audioop, _name)

__all__ = [name for name in globals() if not name.startswith("_")]
