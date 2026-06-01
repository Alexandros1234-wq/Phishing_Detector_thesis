import sqlite3

# =========================================
# DATABASE CONNECTION
# =========================================

conn = sqlite3.connect(

    "phishing.db",

    check_same_thread=False

)

cursor = conn.cursor()

# =========================================
# CREATE TABLE
# =========================================

cursor.execute("""

CREATE TABLE IF NOT EXISTS logs (

    id INTEGER PRIMARY KEY AUTOINCREMENT,

    domain TEXT NOT NULL,

    score REAL NOT NULL,

    prediction TEXT NOT NULL,

    reason TEXT,

    timestamp TEXT DEFAULT CURRENT_TIMESTAMP

)

""")

conn.commit()

# =========================================
# SAVE LOG
# =========================================

def save_log(

    domain,
    score,
    prediction,
    reason=""

):

    try:

        cursor.execute(

            """

            INSERT INTO logs (

                domain,
                score,
                prediction,
                reason

            )

            VALUES (?, ?, ?, ?)

            """,

            (

                domain,
                score,
                prediction,
                reason

            )

        )

        conn.commit()

        print(

            f"[DB] Saved -> "

            f"{domain} | "

            f"{score} | "

            f"{prediction}"

        )

    except Exception as e:

        print(

            "[DATABASE ERROR]",

            e

        )

# =========================================
# GET ALL LOGS
# =========================================

def get_logs():

    try:

        cursor.execute(

            """

            SELECT *

            FROM logs

            ORDER BY id DESC

            """

        )

        return cursor.fetchall()

    except Exception as e:

        print("[DATABASE ERROR]", e)

        return []

# =========================================
# CLEAR LOGS
# =========================================

def clear_logs():

    try:

        cursor.execute(

            """

            DELETE FROM logs

            """

        )

        conn.commit()

        print("[DB] Logs cleared")

    except Exception as e:

        print("[DATABASE ERROR]", e)

# =========================================
# TESTING
# =========================================

if __name__ == "__main__":

    print("\nDATABASE TEST\n")

    save_log(

        "paypal-secure-login.xyz",

        92.4,

        "PHISHING",

        "ML DETECTION"

    )

    logs = get_logs()

    print(logs)