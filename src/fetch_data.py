"""Step 1: Download real malicious and safe URLs into data/urls.csv.

Safe by design: this script ONLY downloads public text lists.
It NEVER visits any suspicious URL.
"""

import random
from pathlib import Path

import pandas as pd
import requests
from tranco import Tranco

OPENPHISH_URL = "https://openphish.com/feed.txt"
PHISHING_DB_URL = (
    "https://raw.githubusercontent.com/Phishing-Database/Phishing.Database"
    "/master/phishing-links-ACTIVE/phishing-links-ACTIVE1.txt"
)
UNB_BENIGN_URL = (
    "https://raw.githubusercontent.com/shreyagopal"
    "/Phishing-Website-Detection-by-Machine-Learning-Techniques"
    "/master/DataFiles/1.Benign_list_big_final.csv"
)
MAX_PER_CLASS = 5000
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "urls.csv"


def fetch_lines(url: str, timeout: int = 20) -> list[str]:
    """Download a plain-text URL list and skip blank/comment lines."""
    response = requests.get(url, timeout=timeout, headers={"User-Agent": "phishguard-student-project"})
    response.raise_for_status()
    lines = []
    for line in response.text.splitlines():
        cleaned = line.strip()
        if cleaned and not cleaned.startswith("#"):
            lines.append(cleaned)
    return lines


def fetch_malicious_urls() -> list[tuple[str, int, str]]:
    """Collect real phishing / malicious URLs (label = 1)."""
    rows: list[tuple[str, int, str]] = []

    print("Downloading OpenPhish feed...")
    openphish = fetch_lines(OPENPHISH_URL)
    print(f"  Got {len(openphish)} URLs from OpenPhish")
    rows.extend((url, 1, "openphish") for url in openphish)

    print("Downloading Phishing.Database active feed...")
    try:
        phish_db = fetch_lines(PHISHING_DB_URL, timeout=30)
        print(f"  Got {len(phish_db)} URLs from Phishing.Database")
        # Keep OpenPhish URLs first, then randomly sample Phishing.Database up to MAX_PER_CLASS
        remaining = max(0, MAX_PER_CLASS - len(rows))
        rng = random.Random(42)
        sampled = rng.sample(phish_db, min(remaining, len(phish_db)))
        rows.extend((url, 1, "phishing_db") for url in sampled)
    except requests.RequestException as exc:
        print(f"  Skipping Phishing.Database (request failed: {exc})")

    return rows


def fetch_safe_urls(count: int) -> list[tuple[str, int, str]]:
    """Collect real legitimate URLs WITH deep paths + Tranco domains (label = 0)."""
    rows: list[tuple[str, int, str]] = []
    rng = random.Random(42)

    # 1. Real deep benign URLs (with paths, query strings, subdomains)
    print("Downloading UNB benign deep-URL list...")
    try:
        unb_lines = fetch_lines(UNB_BENIGN_URL, timeout=30)
        # Skip CSV header if present
        unb_urls = [u for u in unb_lines if u.lower().startswith(("http://", "https://"))]
        print(f"  Got {len(unb_urls)} real benign URLs from UNB list")
        unb_target = int(count * 0.8)
        for u in rng.sample(unb_urls, min(unb_target, len(unb_urls))):
            rows.append((u, 0, "unb_benign"))
    except requests.RequestException as exc:
        print(f"  Skipping UNB list (request failed: {exc})")

    # 2. Fill the rest with top Tranco domains
    remaining = max(0, count - len(rows))
    if remaining > 0:
        print(f"Downloading Tranco top {remaining} safe domains...")
        tranco_client = Tranco(cache=True, cache_dir=".tranco")
        top_domains = tranco_client.list().top(remaining)
        rows.extend((f"https://{domain}", 0, "tranco") for domain in top_domains)
        print(f"  Got {len(top_domains)} safe domains from Tranco")

    return rows


def main() -> None:
    malicious_rows = fetch_malicious_urls()
    if not malicious_rows:
        raise RuntimeError("No malicious URLs downloaded. Check your internet connection.")

    # Remove duplicate malicious URLs first so we know how many safe ones to match
    mal_df = pd.DataFrame(malicious_rows, columns=["url", "label", "source"])
    mal_df = mal_df.drop_duplicates(subset=["url"]).head(MAX_PER_CLASS)

    # Match safe count to malicious count (balanced 50/50 dataset)
    safe_rows = fetch_safe_urls(count=len(mal_df))
    safe_df = pd.DataFrame(safe_rows, columns=["url", "label", "source"])

    # Combine, drop any URL that somehow appears in both, and save
    df = pd.concat([mal_df, safe_df], ignore_index=True)
    df = df.drop_duplicates(subset=["url"], keep=False).reset_index(drop=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)

    print("\nSaved dataset to:", OUT_PATH)
    print("Total rows:", len(df))
    print("\nCounts by source:")
    print(df.groupby(["source", "label"]).size())

    # Quick shortcut/bias check (helps spot traps like bare homepages vs deep paths!)
    df["_https"] = df["url"].str.lower().str.startswith("https://")
    df["_has_path"] = df["url"].str.replace(r"^https?://", "", regex=True).str.contains("/", regex=False)
    df["_len"] = df["url"].str.len()
    print("\nDataset Bias Check (label 0=safe, 1=phishing):")
    print(df.groupby("label")[["_https", "_has_path", "_len"]].mean().round(3))

    print("\nSample rows:")
    print(df[["url", "label", "source"]].sample(min(6, len(df)), random_state=42).to_string(index=False))


if __name__ == "__main__":
    main()
