# ============================================================
#  ml_model.py  —  ClueQuest Player Skill Classifier
#  Classifies players as: Beginner | Intermediate | Expert
# ============================================================
#
#  HOW IT WORKS:
#  1. Load player records from SQLite
#  2. Assign skill labels using simple rules
#  3. Train a Decision Tree to learn those patterns
#  4. Predict skill level for any player
#
#  IMPORTANT: If the DB has fewer than MIN_ROWS records,
#  the function falls back to rule-based labelling so the
#  UI always shows a real level — never "Not enough data".
# ============================================================

import sqlite3
import numpy  as np
import pandas as pd
from sklearn.tree            import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics         import classification_report

DB_PATH  = "cluequest.db"
MIN_ROWS = 10          # minimum rows needed to train the Decision Tree
_model   = None        # trained model stored here after train_model() runs


# ────────────────────────────────────────────────────────────
#  STEP 1 — Load data from SQLite
# ────────────────────────────────────────────────────────────

def load_data():
    """Pull every row from player_data. Returns DataFrame or None."""
    try:
        conn = sqlite3.connect(DB_PATH)
        df   = pd.read_sql_query("SELECT * FROM player_data", conn)
        conn.close()
        return None if df.empty else df
    except Exception as e:
        print(f"[ml_model] Could not load data: {e}")
        return None


# ────────────────────────────────────────────────────────────
#  STEP 2 — Label rules  (also used as direct fallback)
# ────────────────────────────────────────────────────────────

def _apply_rules(wrong_attempts, hints_used, games_played=1):
    """
    Core labelling logic.

      Expert       -> 0 wrong AND 0 hints (perfect run)
      Intermediate -> won at least 50% of cases played
      Beginner     -> lost more than 50% of cases played

    Using accuracy_rate means 1 wrong out of 1 game = Beginner,
    but 1 wrong out of 4 games = Intermediate (75% correct).
    """
    games_played  = max(games_played, 1)          # avoid divide-by-zero
    correct       = games_played - wrong_attempts
    accuracy_rate = correct / games_played        # 0.0 to 1.0

    if wrong_attempts == 0 and hints_used == 0:
        return "Expert"
    elif accuracy_rate >= 0.5:
        return "Intermediate"
    else:
        return "Beginner"

def assign_label(row):
    """Wrapper so pandas .apply() can call _apply_rules."""
    return _apply_rules(row["wrong_attempts"], row["hints_used"])


# ────────────────────────────────────────────────────────────
#  STEP 3 — Preprocess
# ────────────────────────────────────────────────────────────

def preprocess(df):
    """Clean the DataFrame and attach skill labels."""
    features = ["wrong_attempts", "time_taken", "hints_used"]
    df = df[features].copy()
    df.dropna(inplace=True)
    df.fillna(0, inplace=True)
    df = df.astype(int)
    df["skill_level"] = df.apply(assign_label, axis=1)
    return df


# ────────────────────────────────────────────────────────────
#  STEP 4 — Train the Decision Tree
# ────────────────────────────────────────────────────────────

def train_model():
    """
    Train a DecisionTreeClassifier on player_data.
    Returns "Model trained!" or "Not enough data".
    Safe to call even when the DB is empty.
    """
    global _model

    df = load_data()

    if df is None or len(df) < MIN_ROWS:
        count = 0 if df is None else len(df)
        print(f"[ml_model] {count} rows — need {MIN_ROWS} to train. Using rule-based fallback.")
        return "Not enough data"

    df = preprocess(df)

    if len(df) < MIN_ROWS:
        return "Not enough data"

    X = df[["wrong_attempts", "time_taken", "hints_used"]]
    y = df["skill_level"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    clf = DecisionTreeClassifier(max_depth=4, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    print("\n[ml_model] ── Decision Tree trained ──")
    print(classification_report(y_test, y_pred, zero_division=0))

    _model = clf
    return "Model trained!"


# ────────────────────────────────────────────────────────────
#  STEP 5 — Predict  (ALWAYS returns a real label)
# ────────────────────────────────────────────────────────────

def predict_user_level(wrong_attempts, time_taken, hints_used, games_played=1):
    """
    Predict the skill level for one player.

    Parameters:
      wrong_attempts (int) — total wrong suspect guesses
      time_taken     (int) — total seconds spent
      hints_used     (int) — total hints revealed

    Returns:
      "Expert" | "Intermediate" | "Beginner"
      — always returns one of these three, never fails silently.

    How it decides:
      1. If the Decision Tree is trained  → use the model
      2. Otherwise (not enough DB rows)   → apply the rules directly
         This guarantees a correct result even with 0 rows in the DB.
    """
    global _model

    # Try to get a trained model (safe even if DB is empty)
    if _model is None:
        train_model()

    # ── Path A: use the trained Decision Tree ────────────────
    if _model is not None:
        try:
            features = pd.DataFrame(
                [[wrong_attempts, time_taken, hints_used]],
                columns=["wrong_attempts", "time_taken", "hints_used"]
            )
            return _model.predict(features)[0]
        except Exception as e:
            print(f"[ml_model] Model prediction failed ({e}), using rule fallback")

    # ── Path B: not enough data yet → apply rules directly ───
    # This is why the UI always shows Beginner / Intermediate / Expert
    # even before the player has played 10+ games.
    label = _apply_rules(wrong_attempts, hints_used, games_played)
    print(f"[ml_model] Rule fallback → wrong={wrong_attempts}, hints={hints_used} → {label}")
    return label


# ────────────────────────────────────────────────────────────
#  STEP 6 — Self-test
# ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 50)
    print("  ClueQuest ML — Self Test")
    print("=" * 50)

    status = train_model()
    print(f"\nTrain result: {status}")

    print("\n── Predictions (always works, with or without DB) ──")
    test_cases = [
        (0,  25, 0,  "Expert       (0 wrong, 0 hints)"),
        (1,  45, 0,  "Intermediate (1 wrong, 0 hints)"),
        (0,  30, 1,  "Intermediate (0 wrong, 1 hint)"),
        (2,  60, 0,  "Beginner     (2 wrong, 0 hints)"),
        (3,  90, 2,  "Beginner     (3 wrong, 2 hints)"),
        (4, 110, 3,  "Beginner     (4 wrong, 3 hints)"),
    ]

    all_pass = True
    for wrong, time_s, hints, note in test_cases:
        level = predict_user_level(wrong, time_s, hints)
        expected = note.split()[0]
        ok = "✅" if level == expected else "❌"
        if level != expected:
            all_pass = False
        print(f"  {ok}  wrong={wrong}, hints={hints}  →  {level}  ({note})")

    print()
    print("✅ All tests passed!" if all_pass else "❌ Some tests failed — check logic above")