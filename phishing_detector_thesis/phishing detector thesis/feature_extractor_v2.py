"""
Improved feature extractor.

Major upgrades vs v1:
  - Works on the *full URL* (not just the domain) when available, so the
    model can learn from the path / query as well — phishtank and urlhaus
    give us full URLs and that signal was being thrown away.
  - 23 features (vs 9 originally), including ratios instead of raw counts,
    brand-impersonation detection, punycode detection, path/query stats,
    longest token length, vowel/consonant ratio, etc.
  - tldextract runs offline (no network call to publicsuffix at import time).
"""

import math
import re
import numpy as np
import tldextract

# offline tldextract — no network calls
_TLD = tldextract.TLDExtract(suffix_list_urls=(), fallback_to_snapshot=True)


SUSPICIOUS_WORDS = [
    "login", "secure", "verify", "update", "bank", "paypal", "account",
    "signin", "confirm", "password", "wallet", "webscr", "ebay", "amazon",
    "appleid", "support", "billing", "invoice", "office365", "microsoft",
    "netflix", "free", "bonus", "prize", "gift", "win", "click", "auth",
]

# tld families that show up disproportionately in abuse feeds
RISKY_TLDS = {
    "tk", "xyz", "top", "ru", "cn", "ml", "ga", "cf", "gq", "icu", "site",
    "online", "click", "buzz", "live", "shop", "fit", "rest", "monster",
    "loan", "work", "support", "country", "stream", "download", "men",
}

BRAND_KEYWORDS = [
    "paypal", "apple", "google", "microsoft", "amazon", "facebook",
    "instagram", "netflix", "bank", "chase", "wellsfargo", "tiktok",
    "whatsapp", "roblox", "office", "outlook", "linkedin", "dropbox",
]

# common look-alike substitutions used to impersonate brands
HOMOGLYPHS = {
    "0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t",
}

URL_SHORTENERS = {
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd",
    "buff.ly", "rebrand.ly", "shorte.st", "cutt.ly",
}


def _entropy(s):
    if not s:
        return 0.0
    probs = [s.count(c) / len(s) for c in set(s)]
    return -sum(p * math.log2(p) for p in probs)


def _strip_scheme(url):
    return re.sub(r"^https?://", "", url, flags=re.I)


def normalize(url):
    """Normalize a URL/domain to a domain-only lowercase string."""
    url = url.lower().strip()
    url = _strip_scheme(url)
    domain = url.split("/", 1)[0]
    if domain.startswith("www."):
        domain = domain[4:]
    # strip any port
    domain = domain.split(":", 1)[0]
    return domain


def _looks_like_brand_impersonation(domain):
    """True if the domain *contains* a known brand but the registered
    domain is not actually the brand. Catches things like
    paypal-security.example.com, secure-paypa1.tk, etc."""
    ext = _TLD(domain)
    registered = ext.domain  # e.g. 'paypal' for paypal.com
    full = domain.replace(".", "")
    # de-homoglyph
    deh = "".join(HOMOGLYPHS.get(c, c) for c in full)
    for brand in BRAND_KEYWORDS:
        if brand in deh and registered != brand:
            return 1
    return 0


def extract_features(url):
    """Return a 2-D numpy array (1, n_features) of lexical features.

    Accepts either a bare domain or a full URL — both phishtank and
    urlhaus dump full URLs, which is more signal than just the domain.
    """
    raw = url.strip()
    stripped = _strip_scheme(raw)
    # split into domain / path
    if "/" in stripped:
        domain_part, path_part = stripped.split("/", 1)
        path_part = "/" + path_part
    else:
        domain_part, path_part = stripped, ""
    if domain_part.startswith("www."):
        domain_part = domain_part[4:]
    domain_part = domain_part.split(":", 1)[0].lower()

    ext = _TLD(domain_part)
    full_text = (domain_part + path_part).lower()

    n_chars = max(len(domain_part), 1)
    n_full = max(len(full_text), 1)

    digit_count = sum(c.isdigit() for c in domain_part)
    letter_count = sum(c.isalpha() for c in domain_part)
    vowel_count = sum(c in "aeiou" for c in domain_part)
    consonant_count = max(letter_count - vowel_count, 0)

    tokens = re.split(r"[.\-_/]", domain_part)
    longest_token = max((len(t) for t in tokens if t), default=0)

    suspicious_hits = sum(w in full_text for w in SUSPICIOUS_WORDS)
    has_at = int("@" in raw)
    has_punycode = int("xn--" in domain_part)
    is_shortener = int(f"{ext.domain}.{ext.suffix}" in URL_SHORTENERS)
    has_https = int(raw.lower().startswith("https://"))
    is_ip_literal = int(bool(re.fullmatch(r"[\d.]+", domain_part)))

    features = [
        len(domain_part),                                      # 1
        len(full_text),                                        # 2
        domain_part.count("."),                                # 3
        domain_part.count("-"),                                # 4
        _entropy(domain_part),                                 # 5
        len(ext.subdomain),                                    # 6
        ext.subdomain.count("."),                              # 7  # subdomain depth
        digit_count,                                           # 8
        digit_count / n_chars,                                 # 9  # digit ratio
        letter_count / n_chars,                                # 10
        vowel_count / max(letter_count, 1),                    # 11 # vowel/letter
        consonant_count / max(letter_count, 1),                # 12
        longest_token,                                         # 13
        is_ip_literal,                                         # 14
        suspicious_hits,                                       # 15 # count, not bool
        int(ext.suffix.split(".")[-1] in RISKY_TLDS),          # 16
        _looks_like_brand_impersonation(domain_part),          # 17
        has_at,                                                # 18
        has_punycode,                                          # 19
        is_shortener,                                          # 20
        has_https,                                             # 21
        len(path_part),                                        # 22
        path_part.count("/"),                                  # 23
    ]
    return np.array(features, dtype=float).reshape(1, -1)


FEATURE_NAMES = [
    "domain_len", "full_len", "dots", "hyphens", "entropy",
    "subdomain_len", "subdomain_depth", "digit_count", "digit_ratio",
    "letter_ratio", "vowel_ratio", "consonant_ratio", "longest_token",
    "is_ip_literal", "suspicious_word_hits", "risky_tld",
    "brand_impersonation", "has_at", "has_punycode", "is_shortener",
    "has_https", "path_len", "path_slashes",
]
