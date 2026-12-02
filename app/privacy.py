"""Accept a connection only from this computer."""

from __future__ import annotations

_LOOPBACK = {"127.0.0.1", "::1"}


def client_is_local(host: str | None) -> bool:
    """The TCP peer is this machine, not another machine on the network."""
    name = (host or "").split("%", 1)[0].strip().lower()
    if name.startswith("::ffff:"):
        name = name.removeprefix("::ffff:")
    return name in _LOOPBACK


def host_is_local(value: str | None) -> bool:
    """The Host header names this machine."""
    if not value:
        return False
    text = value.strip().lower()
    if text.startswith("["):
        end = text.find("]")
        name = text[1:end] if end > 1 else ""
    elif text.count(":") == 1:
        name = text.split(":", 1)[0]
    else:
        name = text
    return name in _LOOPBACK or name == "localhost"
