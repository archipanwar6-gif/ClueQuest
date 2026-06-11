from flask import Flask, render_template, request, redirect, url_for, session
import sqlite3
import json
import os
import time
from ml_model import train_model, predict_user_level

app = Flask(__name__)
app.secret_key = "cluequest_secret_key_2024"

# ─────────────────────────────────────────────
# DATABASE SETUP
# ─────────────────────────────────────────────

def get_db():
    conn = sqlite3.connect("cluequest.db")
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS scores (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            score INTEGER NOT NULL
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS player_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            wrong_attempts INTEGER DEFAULT 0,
            time_taken INTEGER DEFAULT 30,
            hints_used INTEGER DEFAULT 0
        )
    """)
    conn.commit()
    conn.close()

# ─────────────────────────────────────────────
# LOAD CASES FROM JSON
# ─────────────────────────────────────────────

def load_cases():
    with open("cases.json", "r") as f:
        return json.load(f)

def get_case(case_id):
    cases = load_cases()
    for case in cases:
        if case["id"] == str(case_id):
            return case
    return None

# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────

@app.route("/")
def home():
    if "username" not in session:
        return redirect(url_for("login"))
    cases = load_cases()
    return render_template("home.html", cases=cases, username=session["username"])


@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        action   = request.form.get("action")
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()

        if not username or not password:
            error = "Please fill in both fields."
            return render_template("login.html", error=error)

        conn   = get_db()
        cursor = conn.cursor()

        if action == "register":
            existing = cursor.execute(
                "SELECT id FROM users WHERE username = ?", (username,)
            ).fetchone()
            if existing:
                error = "Username already taken. Please choose another."
            else:
                cursor.execute(
                    "INSERT INTO users (username, password) VALUES (?, ?)",
                    (username, password)
                )
                conn.commit()
                session["username"] = username
                conn.close()
                return redirect(url_for("home"))

        elif action == "login":
            user = cursor.execute(
                "SELECT * FROM users WHERE username = ? AND password = ?",
                (username, password)
            ).fetchone()
            if user:
                session["username"] = username
                conn.close()
                return redirect(url_for("home"))
            else:
                error = "Wrong username or password."

        conn.close()
    return render_template("login.html", error=error)


@app.route("/logout")
def logout():
    session.pop("username", None)
    return redirect(url_for("login"))


@app.route("/game/<case_id>")
def game(case_id):
    if "username" not in session:
        return redirect(url_for("login"))
    case = get_case(case_id)
    if not case:
        return "Case not found!", 404
    all_cases = load_cases()
    return render_template("game.html", case=case, all_cases=all_cases, username=session["username"])


@app.route("/submit", methods=["POST"])
def submit():
    if "username" not in session:
        return redirect(url_for("login"))

    username = session["username"]
    case_id  = request.form.get("case_id")
    chosen      = request.form.get("suspect")
    hints_used  = int(request.form.get("hints_used", 0))

    case = get_case(case_id)
    if not case:
        return "Case not found!", 404

    is_correct     = (chosen == case["answer"])
    score          = 10 if is_correct else 0
    wrong_attempts = 0  if is_correct else 1

    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("INSERT INTO scores (username, score) VALUES (?, ?)", (username, score))
    cursor.execute(
        "INSERT INTO player_data (username, wrong_attempts, time_taken, hints_used) VALUES (?, ?, ?, ?)",
        (username, wrong_attempts, 30, hints_used)
    )
    conn.commit()
    conn.close()

    all_cases    = load_cases()
    next_case_id = None
    for i, c in enumerate(all_cases):
        if c["id"] == str(case_id):
            if i + 1 < len(all_cases):
                next_case_id = all_cases[i + 1]["id"]
            break

    return render_template(
        "result.html",
        case=case, chosen=chosen, is_correct=is_correct,
        score=score, next_case_id=next_case_id, username=username
    )


@app.route("/dashboard")
def dashboard():
    if "username" not in session:
        return redirect(url_for("login"))

    conn   = get_db()
    cursor = conn.cursor()

    scores = cursor.execute("""
        SELECT username, SUM(score) as total_score, COUNT(*) as cases_played
        FROM scores
        GROUP BY username
        ORDER BY total_score DESC
    """).fetchall()

    my_data = cursor.execute("""
        SELECT SUM(wrong_attempts) as total_wrong,
               SUM(hints_used)     as total_hints
        FROM player_data WHERE username = ?
    """, (session["username"],)).fetchone()

    conn.close()
    return render_template("dashboard.html", scores=scores, my_data=my_data, username=session["username"])


# ─────────────────────────────────────────────
# ML SKILL ANALYSIS ROUTE  ← NEW
# ─────────────────────────────────────────────

@app.route("/skill")
def skill():
    """
    Show the player their ML-predicted skill level
    plus a breakdown of all players' levels.
    """
    if "username" not in session:
        return redirect(url_for("login"))

    username = session["username"]
    conn     = get_db()
    cursor   = conn.cursor()

    # ── Fetch this user's totals ─────────────────────────
    my_row = cursor.execute("""
        SELECT
            COALESCE(SUM(wrong_attempts), 0) AS wrong,
            COALESCE(SUM(time_taken),     0) AS time_s,
            COALESCE(SUM(hints_used),     0) AS hints,
            COUNT(*)                         AS games_played
        FROM player_data
        WHERE username = ?
    """, (username,)).fetchone()

    wrong      = my_row["wrong"]
    time_s     = my_row["time_s"]
    hints      = my_row["hints"]
    games      = my_row["games_played"]

    # ── Run the ML prediction ────────────────────────────
    my_level = predict_user_level(wrong, time_s, hints, games)

    # ── Build per-player levels for the class table ──────
    all_players_raw = cursor.execute("""
        SELECT
            username,
            COALESCE(SUM(wrong_attempts), 0) AS wrong,
            COALESCE(SUM(time_taken),     0) AS time_s,
            COALESCE(SUM(hints_used),     0) AS hints,
            COUNT(*)                         AS games
        FROM player_data
        GROUP BY username
    """).fetchall()

    conn.close()

    all_players = []
    level_counts = {"Expert": 0, "Intermediate": 0, "Beginner": 0}

    for p in all_players_raw:
        lvl = predict_user_level(p["wrong"], p["time_s"], p["hints"], p["games"])
        all_players.append({
            "username": p["username"],
            "wrong":    p["wrong"],
            "hints":    p["hints"],
            "games":    p["games"],
            "level":    lvl
        })
        if lvl in level_counts:
            level_counts[lvl] += 1

    return render_template(
        "skill.html",
        username   = username,
        my_level   = my_level,
        wrong      = wrong,
        time_s     = time_s,
        hints      = hints,
        games      = games,
        all_players= all_players,
        level_counts= level_counts,
    )


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

init_db()
train_model()   # train ML model on startup (safe if DB is empty)

if __name__ == "__main__":
    print("✅ ClueQuest is running at http://127.0.0.1:5000")
    app.run(debug=True)