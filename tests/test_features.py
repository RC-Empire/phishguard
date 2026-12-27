"""Unit tests for static URL feature extraction and explanations."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from features import (  # noqa: E402
    brand_spoof_flag,
    explain_url,
    extract_features,
    has_raw_ip,
    parse_host,
    shannon_entropy,
)


def test_parse_host_strips_www_and_handles_missing_scheme():
    scheme, host, _ = parse_host("https://WWW.Google.com/search?q=gt")
    assert scheme == "https"
    assert host == "google.com"

    scheme2, host2, _ = parse_host("github.com/login")
    assert scheme2 == ""
    assert host2 == "github.com"


def test_shannon_entropy_orders_normal_below_random():
    assert shannon_entropy("") == 0.0
    assert shannon_entropy("aaaa") == 0.0
    assert shannon_entropy("google.com") < shannon_entropy("jmks4cdrun-ylpxtpli-7r4p8g.pages.dev")


def test_has_raw_ip_detects_direct_and_embedded_ipv4():
    assert has_raw_ip("192.168.1.10") == 1
    assert has_raw_ip("login.38.47.116.64.sslip.io") == 1
    assert has_raw_ip("github.com") == 0


def test_brand_spoof_flag_distinguishes_real_vs_fake():
    assert brand_spoof_flag("cb-apple-pay.vercel.app") == 1
    assert brand_spoof_flag("paypal-verify.evil.xyz") == 1
    assert brand_spoof_flag("canvas.gatech.edu") == 0
    assert brand_spoof_flag("google.com") == 0


def test_extract_features_handles_empty_url():
    feats = extract_features("")
    assert feats["hostname_length"] == 0.0
    assert feats["digit_ratio_host"] == 0.0
    assert feats["num_subdomains"] == 0.0


def test_extract_features_flags_punycode_and_shortener():
    puny = extract_features("https://xn--pple-43d.com/login")
    assert puny["has_punycode"] == 1.0

    short = extract_features("https://bit.ly/3abcXYZ")
    assert short["is_shortener"] == 1.0


def test_explain_url_catches_common_phishing_tricks():
    reasons = explain_url("http://login.38.47.116.64.sslip.io/signin")
    joined = " ".join(reasons).lower()
    assert "ip address" in joined
    assert "dynamic-dns" in joined
    assert "https" in joined
