from scapy.all import sniff, DNSQR
import requests
import time
import joblib
from datetime import datetime

from database import save_log
from feature_extractor_v2 import (
    extract_features,
    normalize,
    FEATURE_NAMES
)

# =========================================
# CONFIGURATION
# =========================================

MODEL_PATH = "model.pkl"

# Threshold selected after experimental
# evaluation using precision/recall analysis.
# 65 provides a balanced decision point
# between false positives and phishing recall.
RISK_THRESHOLD = 65

CACHE_TTL = 3600

ENABLE_DEBUG = True

# =========================================
# WHITELIST
# =========================================

WHITELIST = {
    "google.com",
    "youtube.com",
    "github.com",
    "wikipedia.org",
    "microsoft.com"
}

TRUSTED_ROOTS = {
    "microsoft.com",
    "office.com",
    "github.com",
    "google.com",
    "avcdn.net"
}

# =========================================
# BLACKLIST SOURCES
# =========================================



BLACKLIST_URLS = [
    "https://urlhaus.abuse.ch/downloads/text/",
    "https://openphish.com/feed.txt"
]


CACHE_TTL=3600
blacklist_cache = {
    "data": set(),
    "last_update": 0
}

# LOAD MODEL
try:
    model = joblib.load(MODEL_PATH)
    print("[INFO] Model loaded successfully")

except Exception as e:
    print("[ERROR] Failed to load model:", e)
    exit()
# DEDUP CACHE

seen_domains = set()

# WHITELIST CHECKS

def is_whitelisted(domain):

    return any(
        domain == safe or domain.endswith("." + safe)
        for safe in WHITELIST
    )

def is_trusted(domain):

    return any(
        domain == root or domain.endswith("." + root)
        for root in TRUSTED_ROOTS
    )


# BLACKLIST LOADING


def load_blacklist():

    global blacklist_cache

    now = time.time()

    if now - blacklist_cache["last_update"] < CACHE_TTL:
        return blacklist_cache["data"]

    print("[INFO] Updating blacklist cache...")

    new_blacklist = set()

    for url in BLACKLIST_URLS:

        try:
            response = requests.get(url, timeout=10)

            if response.status_code == 200:

                for line in response.text.splitlines():

                    line = line.strip()

                    if not line:
                        continue

                    if line.startswith("#"):
                        continue

                    normalized = normalize(line)

                    if normalized:
                        new_blacklist.add(normalized)

        except Exception as e:
            print(f"[WARNING] Failed loading {url}: {e}")

    blacklist_cache["data"] = new_blacklist
    blacklist_cache["last_update"] = now

    print(f"[INFO] Loaded {len(new_blacklist)} blacklist entries")

    return new_blacklist

# =========================================
# ALERT
# =========================================

def alert(domain, score, reason):

    print("\n==============================")
    print("PHISHING ALERT")
    print("==============================")
    print("DOMAIN:", domain)
    print("RISK SCORE:", score)
    print("REASON:", reason)
    print("TIME:", datetime.now())

# =========================================
# FEATURE DEBUGGING
# =========================================

def print_feature_analysis(features):

    print("\n[FEATURE ANALYSIS]")

    for name, value in zip(FEATURE_NAMES, features[0]):
        print(f"{name}: {value}")

# =========================================
# DOMAIN PROCESSING
# =========================================

def process(domain):

    try:
        domain = normalize(domain)

        if not domain:
            return

        print("\n===================================")
        print("DNS QUERY:", domain)
        print("===================================")

        # Deduplication
        if domain in seen_domains:
            return

        seen_domains.add(domain)

        # Whitelist
        if is_whitelisted(domain):

            print("[SAFE - WHITELIST]")

            save_log(
                domain,
                0,
                "SAFE",
                "WHITELIST"
            )

            return

        # Trusted roots
        if is_trusted(domain):

            print("[SAFE - TRUSTED ROOT]")

            save_log(
                domain,
                0,
                "SAFE",
                "TRUSTED ROOT"
            )

            return

        # Blacklist check
        blacklist = load_blacklist()

        if domain in blacklist:

            alert(
                domain,
                100,
                "BLACKLIST MATCH"
            )

            save_log(
                domain,
                100,
                "PHISHING",
                "BLACKLIST MATCH"
            )

            return

        # Feature extraction
        X = extract_features(domain)

        if ENABLE_DEBUG:
            print_feature_analysis(X)

        # Machine learning prediction
        prediction = model.predict(X)[0]
        probability = model.predict_proba(X)[0][1]
        score = round(probability * 100, 2)

        print("\n[ML RESULT]")
        print("Prediction:", prediction)
        print("Probability:", probability)
        print("Risk Score:", score)

        # Decision engine
        if score >= RISK_THRESHOLD:

            alert(
                domain,
                score,
                "ML DETECTION"
            )

            save_log(
                domain,
                score,
                "PHISHING",
                "ML DETECTION"
            )

        else:

            print("[SAFE DOMAIN]")

            save_log(
                domain,
                score,
                "SAFE",
                "LOW RISK SCORE"
            )

    except Exception as e:
        print("[ERROR] Processing failed:", e)

# =========================================
# PACKET HANDLER
# =========================================

def handler(packet):

    try:
        if packet.haslayer(DNSQR):

            domain = packet[DNSQR].qname.decode().rstrip(".")

            process(domain)

    except Exception as e:
        print("[HANDLER ERROR]", e)

# =========================================
# START SYSTEM
# =========================================

print("\n======================================")
print("DNS PHISHING DETECTION SYSTEM STARTED")
print("======================================")

print("\n[IMPORTANT]")
print("Current implementation monitors UDP/53 DNS traffic.")
print("DoH, DoT and TCP/53 are not fully supported.\n")

sniff(
    filter="udp port 53",
    prn=handler,
    store=False
)