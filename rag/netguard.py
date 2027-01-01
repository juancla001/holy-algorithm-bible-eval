"""netguard.py: make the RAG scripts loopback-only, in-process. Import it FIRST.

Why: the dependency set contains nltk and tiktoken, which can download data at runtime
(stopwords / punkt / BPE files) from hosts nobody reviewed. This project talks to exactly one
thing: the local Ollama on 127.0.0.1. Anything else should fail loudly, not silently work.

What it does:
  * patches socket.socket.connect / connect_ex / socket.getaddrinfo / gethostbyname so a
    non-loopback destination raises OSError("netguard: blocked ...");
  * drops proxy variables (a proxy would carry loopback traffic out of the machine) and forces
    offline flags + empty cache dirs for the libraries that would otherwise fetch data.

What it is NOT: a sandbox. Native code (a C extension, a subprocess) can open sockets without
going through Python's socket module. It catches the realistic failure (a pure-Python library
deciding to download something). The OS-level answer would be a firewall rule or a network
namespace; that is outside this project.

Standard library only.
"""
from __future__ import annotations

import ipaddress
import os
import socket
from pathlib import Path

_CACHE = Path(__file__).resolve().parent / ".cache"
_installed = False
_blocked: list[str] = []          # every blocked attempt, so a run can report "0 blocked"


def _is_loopback(host) -> bool:
    if host is None:
        return True                # getaddrinfo(None, port) = wildcard/loopback lookup
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    host = str(host).strip("[]")
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False               # a real hostname: refuse, do not resolve it


def blocked_attempts() -> list[str]:
    return list(_blocked)


def install() -> None:
    """Idempotent. Call once, before importing anything that might open a socket."""
    global _installed
    if _installed:
        return
    _installed = True

    # --- environment: no proxies, offline flags, empty/own cache dirs -------------------
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        os.environ.pop(var, None)
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost,::1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["DO_NOT_TRACK"] = "1"
    os.environ["ANONYMIZED_TELEMETRY"] = "False"
    for name, sub in (("NLTK_DATA", "nltk_empty"), ("TIKTOKEN_CACHE_DIR", "tiktoken_empty"),
                      ("LLAMA_INDEX_CACHE_DIR", "llama_index")):
        d = _CACHE / sub
        d.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(d)

    # --- socket patches -------------------------------------------------------------------
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_getaddrinfo = socket.getaddrinfo
    real_gethostbyname = socket.gethostbyname

    def _check(addr, what: str) -> None:
        host = addr[0] if isinstance(addr, tuple) and addr else None
        if not isinstance(addr, tuple) or not _is_loopback(host):
            msg = f"{what} -> {addr!r}"
            _blocked.append(msg)
            raise OSError(f"netguard: blocked non-loopback {msg}")

    def connect(self, address):
        _check(address, "connect")
        return real_connect(self, address)

    def connect_ex(self, address):
        _check(address, "connect_ex")
        return real_connect_ex(self, address)

    def getaddrinfo(host, *args, **kwargs):
        if not _is_loopback(host):
            _blocked.append(f"getaddrinfo -> {host!r}")
            raise OSError(f"netguard: blocked DNS lookup of {host!r}")
        return real_getaddrinfo(host, *args, **kwargs)

    def gethostbyname(host):
        if not _is_loopback(host):
            _blocked.append(f"gethostbyname -> {host!r}")
            raise OSError(f"netguard: blocked DNS lookup of {host!r}")
        return real_gethostbyname(host)

    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex
    socket.getaddrinfo = getaddrinfo
    socket.gethostbyname = gethostbyname


def selftest() -> None:
    """NEGATIVE tests: the guard must refuse a public IP and a public name. Raises if it does not.

    A literal-IP connect is refused before any packet leaves, so this test sends nothing.
    """
    install()
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(1)
    try:
        s.connect(("1.1.1.1", 443))
    except OSError as e:
        assert "netguard" in str(e), f"refused for another reason: {e}"
    else:
        raise AssertionError("netguard did not block a public IP connect")
    finally:
        s.close()
    try:
        socket.getaddrinfo("example.com", 443)
    except OSError as e:
        assert "netguard" in str(e), f"lookup failed for another reason: {e}"
    else:
        raise AssertionError("netguard did not block a public DNS lookup")
    assert _is_loopback("127.0.0.1") and _is_loopback("::1") and _is_loopback("localhost")
    assert not _is_loopback("127.0.0.1.evil.com") and not _is_loopback("10.0.0.5")
    print("netguard selftest OK (blocked: public IP connect, public DNS lookup, lookalike hostname)")


if __name__ == "__main__":
    selftest()
