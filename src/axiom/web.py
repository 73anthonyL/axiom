"""Opens web addresses."""

from __future__ import annotations

import ssl
import urllib.request

import certifi


def opened(request, timeout: float, *handlers):
    """Some Pythons for macOS come without certificates, so those of certifi are added."""
    safe = ssl.create_default_context()
    safe.load_verify_locations(certifi.where())
    return urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=safe), *handlers).open(request, timeout=timeout)
