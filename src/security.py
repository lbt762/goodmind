"""Security utilities — SSRF protection and sensitive data sanitization."""

import ipaddress
import re
from urllib.parse import urlparse


def is_safe_url(url: str) -> bool:
    """Validate URL to prevent SSRF attacks.

    Blocks:
    - Non-HTTP(S) schemes (file://, ftp://, etc.)
    - Private/loopback IPs (127.0.0.1, 192.168.x.x, 10.x.x.x)
    - Cloud metadata endpoints (169.254.169.254)
    - Localhost aliases
    """
    try:
        parsed = urlparse(url)

        # 1. Scheme whitelist
        if parsed.scheme not in ("http", "https"):
            return False

        # 2. Block private/loopback IPs
        hostname = parsed.hostname
        if not hostname:
            return False

        # Try to resolve as IP
        try:
            ip = ipaddress.ip_address(hostname)
            if ip.is_private or ip.is_loopback or ip.is_link_local:
                return False
        except ValueError:
            # Not an IP, check for localhost aliases
            if hostname.lower() in ("localhost", "0.0.0.0", "[::]"):
                return False

        # 3. Block cloud metadata endpoints
        if hostname in ("169.254.169.254", "metadata.google.internal"):
            return False

        return True
    except Exception:
        return False


def sanitize_error(error: Exception) -> str:
    """Remove API keys and tokens from error messages."""
    msg = str(error)
    # Redact API key patterns
    msg = re.sub(
        r'(api[_-]?key["\s:=]+)[a-zA-Z0-9_-]{20,}',
        r'\1***REDACTED***',
        msg,
        flags=re.IGNORECASE,
    )
    # Redact Bearer tokens
    msg = re.sub(
        r'(bearer\s+)[a-zA-Z0-9_-]{20,}',
        r'\1***REDACTED***',
        msg,
        flags=re.IGNORECASE,
    )
    return msg


def sanitize_filename(filename: str) -> str:
    """Sanitize filename to prevent path traversal."""
    # Remove path separators and parent directory references
    safe = filename.replace("/", "_").replace("\\", "_").replace("..", "_")
    # Remove Windows illegal chars
    safe = "".join(c if c not in '<>:"|?*' else '_' for c in safe)
    # Limit length
    return safe[:200]
