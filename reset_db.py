"""
reset_db.py  —  Run this ONCE to wipe and rebuild cluequest.db
Usage:  python reset_db.py

WARNING: This deletes all existing scores and player data.
Your user accounts (logins) are kept.
"""

import sqlite3
import os

DB = "cluequest.db"

conn = sqlite3.connect(DB)
cursor = conn.cursor()

# Wipe the tables that had the bad zeros
cursor.execute("DELETE FROM player_data")
cursor.execute("DELETE FROM scores")

# Reset auto-increment counters
cursor.execute("DELETE FROM sqlite_sequence WHERE name='player_data'")
cursor.execute("DELETE FROM sqlite_sequence WHERE name='scores'")

conn.commit()

# Verify
pd_count = conn.execute("SELECT COUNT(*) FROM player_data").fetchone()[0]
sc_count = conn.execute("SELECT COUNT(*) FROM scores").fetchone()[0]
users    = conn.execute("SELECT username FROM users").fetchall()

conn.close()

print("✅ Reset complete!")
print(f"   player_data rows : {pd_count}")
print(f"   scores rows      : {sc_count}")
print(f"   users kept       : {[u[0] for u in users]}")
print()
print("Now run:  python app.py")
print("Play a case and click 💡 Reveal Hint — hints will be counted correctly.")
