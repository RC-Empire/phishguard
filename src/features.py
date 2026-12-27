"""Step 2 (v2): Extract clean, domain/host-focused phishing clues from a URL.

Safe by design: purely string parsing, NEVER visits the URL.

Why host-focused features?
Earlier we discovered that path_length, url_length, and is_https mostly memorized
differences between our data SOURCES (bare Tranco homepages vs. 2016 UNB links vs.
modern phishing feeds) instead of actual phishing signals!
"""

import ipaddress
import math
import re
from collections import Counter
from urllib.parse import urlparse

# Words scammers commonly put in fake links (used for plain-English explanations)
SUSPICIOUS_WORDS = [
    "login", "signin", "sign-in", "verify", "secure", "account",
    "update", "reset", "password", "bank", "confirm", "unlock",
    "suspended", "wallet", "billing", "invoice", "auth",
]

# Well-known brands scammers frequently impersonate
TARGET_BRANDS = [
    "google", "apple", "microsoft", "amazon", "paypal", "netflix",
    "meta", "facebook", "instagram", "chase", "wellsfargo", "github",
    "dropbox", "coinbase", "gatech",
]

# Free hosting / dynamic-DNS domains commonly abused for fake login pages
ABUSED_HOSTING = [
    "sslip.io", "pages.dev", "vercel.app", "netlify.app",
    "workers.dev", "duckdns.org", "ngrok.io", "trycloudflare.com",
    "dynv6.net",
]

# URL shorteners that hide the real destination
SHORTENERS = ["bit.ly", "tinyurl.com", "t.co", "goo.gl", "rb.gy", "is.gd"]


def shannon_entropy(text: str) -> float:
    """Measure how random a string looks (higher = more gibberish)."""
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def parse_host(url: str) -> tuple[str, str, str]:
    """Return (scheme, cleaned_hostname_without_www, full_lower_url)."""
    raw = url.strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+\-.]*://", raw):
        parsed = urlparse("http://" + raw)
        scheme = ""
    else:
        parsed = urlparse(raw)
        scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    return scheme, host, raw.lower()


def has_raw_ip(hostname: str) -> int:
    """Return 1 if the hostname IS an IP address or embeds an IPv4 address."""
    try:
        ipaddress.ip_address(hostname)
        return 1
    except ValueError:
        pass
    if re.search(r"(?:\d{1,3}\.){3}\d{1,3}", hostname):
        return 1
    return 0


def brand_spoof_flag(hostname: str) -> int:
    """Return 1 if a big brand appears in the hostname, NOT as the real domain."""
    parts = hostname.split(".")
    if len(parts) < 2:
        return 0
    registered = parts[-2]
    for brand in TARGET_BRANDS:
        if brand in hostname and brand != registered:
            return 1
    return 0


def extract_features(url: str) -> dict[str, float]:
    """Extract clean, host-focused numeric phishing clues from a URL."""
    _, host, _ = parse_host(url)
    host_len = len(host)
    digits = sum(ch.isdigit() for ch in host)
    parts = host.split(".") if host else []
    sub_count = max(0, len(parts) - 2)

    return {
        "hostname_length": float(host_len),
        "num_subdomains": float(sub_count),
        "num_hyphens_host": float(host.count("-")),
        "digit_ratio_host": float(digits / host_len) if host_len > 0 else 0.0,
        "hostname_entropy": round(shannon_entropy(host), 4),
        "has_punycode": float("xn--" in host),
        "has_ip_in_host": float(has_raw_ip(host)),
        "brand_spoof": float(brand_spoof_flag(host)),
        "is_abused_hosting": float(any(a in host for a in ABUSED_HOSTING)),
        "is_shortener": float(any(host == s or host.endswith("." + s) for s in SHORTENERS)),
    }


def explain_url(url: str) -> list[str]:
    """Return plain-English reasons why a URL looks suspicious."""
    scheme, host, full_lower = parse_host(url)
    f = extract_features(url)
    reasons: list[str] = []

    if f["has_ip_in_host"]:
        reasons.append("Contains a raw IP address in the hostname")
    if f["brand_spoof"]:
        reasons.append("Mentions a major brand name, but it isn't the real domain")
    if f["has_punycode"]:
        reasons.append("Uses punycode (xn--), often used for lookalike domains")
    if f["is_abused_hosting"]:
        reasons.append("Hosted on a free/dynamic-DNS domain frequently abused for phishing")
    if f["is_shortener"]:
        reasons.append("Uses a URL shortener that hides the true destination")
    if f["hostname_entropy"] >= 3.6:
        reasons.append(f"Hostname looks unusually random (entropy={f['hostname_entropy']:.2f})")
    if f["num_subdomains"] >= 2:
        reasons.append(f"Unusually deep subdomain chain ({int(f['num_subdomains'])} subdomains)")
    if "@" in url:
        reasons.append("Contains '@', which browsers ignore before the real host")
    if any(w in full_lower for w in SUSPICIOUS_WORDS):
        reasons.append("Contains account/login keywords (normal on real login pages too)")
    if scheme and scheme != "https":
        reasons.append("Does not use HTTPS encryption")
    return reasons
