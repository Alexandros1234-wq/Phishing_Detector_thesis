from feature_extractor_v2 import normalize

# =========================================
# DATASET PATHS
# =========================================

SAFE_FILE = "datasets/tranco_top1m.csv"

PHISHTANK_FILE = "datasets/phishtank.txt"

URLHAUS_FILE = "datasets/urlhaus.txt"

# =========================================
# LOAD SAFE DOMAINS
# =========================================

def load_safe_domains(limit=None):

    safe = set()

    try:

        with open(SAFE_FILE, "r", encoding="utf-8") as f:

            for line in f:

                line = line.strip()

                if not line:
                    continue

                parts = line.split(",")

                # Tranco format:
                # rank,domain

                if len(parts) > 1:

                    domain = parts[1]

                else:

                    domain = parts[0]

                domain = normalize(domain)

                if "." not in domain:
                    continue

                safe.add(domain)

                if limit and len(safe) >= limit:
                    break

    except Exception as e:

        print("[ERROR] Failed loading safe dataset:", e)

    return safe

# =========================================
# LOAD PHISHTANK
# =========================================

def load_phishtank_domains():

    phishing = set()

    try:

        with open(PHISHTANK_FILE, "r", encoding="utf-8") as f:

            for line in f:

                domain = normalize(line.strip())

                if not domain:
                    continue

                if "." not in domain:
                    continue

                phishing.add(domain)

    except Exception as e:

        print("[ERROR] Failed loading PhishTank:", e)

    return phishing

# =========================================
# LOAD URLHAUS
# =========================================

def load_urlhaus_domains():

    phishing = set()

    try:

        with open(URLHAUS_FILE, "r", encoding="utf-8") as f:

            for line in f:

                line = line.strip()

                # Skip comments
                if not line:
                    continue

                if line.startswith("#"):
                    continue

                domain = normalize(line)

                if not domain:
                    continue

                if "." not in domain:
                    continue

                phishing.add(domain)

    except Exception as e:

        print("[ERROR] Failed loading URLHaus:", e)

    return phishing

# =========================================
# LOAD ALL PHISHING
# =========================================

def load_phishing_domains():

    phishtank = load_phishtank_domains()

    urlhaus = load_urlhaus_domains()

    phishing = phishtank.union(urlhaus)

    return phishing

# =========================================
# DATASET STATISTICS
# =========================================

def dataset_statistics():

    safe = load_safe_domains()

    phishing = load_phishing_domains()

    print("\n==============================")
    print("DATASET STATISTICS")
    print("==============================")

    print("Safe domains     :", len(safe))
    print("Phishing domains :", len(phishing))

# =========================================
# TESTING
# =========================================

if __name__ == "__main__":

    dataset_statistics()