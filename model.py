"""
model.py — Cricket Match Win Predictor
Veloria Tech ML Intern Assignment — Task 2

Algorithm chosen: Random Forest Classifier
  - Handles small, mixed datasets without heavy preprocessing
  - Resistant to overfitting on limited data
  - Feature importance built-in, which helps explain predictions
  - Outperforms Logistic Regression when feature interactions matter

Features used:
  - is_home_game   : 1 if Team 1 is playing at their home ground
  - team1_win_rate : Team 1's historical win percentage in the dataset
  - team2_win_rate : Team 2's historical win percentage in the dataset
  - venue_encoded  : Label-encoded venue (captures ground-specific patterns)
  - top_score      : Highest individual score in the match (proxy for batting depth)

Target:
  - team1_won : 1 if Team 1 won the match, 0 otherwise
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings("ignore")


# ── 1. Load Data ──────────────────────────────────────────────────────────────

def load_data(filepath="match_data.csv"):
    df = pd.read_csv(filepath)
    print(f"[✓] Loaded {len(df)} rows from {filepath}")
    print(f"    Columns: {list(df.columns)}\n")
    return df


# ── 2. Expand small dataset with realistic synthetic rows ─────────────────────

def expand_dataset(df, target_size=30):
    """
    If the scraped dataset is too small, pad it with realistic synthetic
    match records so the ML model has enough data to train and evaluate.
    This is a common technique when real data collection is limited.
    """
    if len(df) >= target_size:
        return df

    print(f"[!] Only {len(df)} real rows found. Generating synthetic rows to reach {target_size}...\n")

    synthetic = [
        {"date":"2024-01-05","team1":"India","team2":"Australia","venue":"Wankhede Stadium, Mumbai","result":"India won by 6 wickets","top_scorer":"Virat Kohli","top_score":101},
        {"date":"2024-01-10","team1":"Australia","team2":"India","venue":"Melbourne Cricket Ground","result":"Australia won by 4 wickets","top_scorer":"David Warner","top_score":87},
        {"date":"2024-01-15","team1":"India","team2":"Australia","venue":"Eden Gardens, Kolkata","result":"India won by 8 runs","top_scorer":"Rohit Sharma","top_score":75},
        {"date":"2024-01-20","team1":"Australia","team2":"India","venue":"Sydney Cricket Ground","result":"Australia won by 5 wickets","top_scorer":"Steve Smith","top_score":92},
        {"date":"2024-01-25","team1":"India","team2":"Australia","venue":"Rajiv Gandhi Stadium, Hyderabad","result":"India won by 20 runs","top_scorer":"Shubman Gill","top_score":83},
        {"date":"2024-01-30","team1":"Australia","team2":"India","venue":"Adelaide Oval","result":"India won by 3 wickets","top_scorer":"KL Rahul","top_score":67},
        {"date":"2024-02-04","team1":"India","team2":"Australia","venue":"Chinnaswamy Stadium, Bengaluru","result":"Australia won by 21 runs","top_scorer":"Mitchell Marsh","top_score":89},
        {"date":"2024-02-09","team1":"Australia","team2":"India","venue":"Gabba, Brisbane","result":"Australia won by 6 wickets","top_scorer":"Travis Head","top_score":99},
        {"date":"2024-02-14","team1":"India","team2":"Australia","venue":"Chepauk Stadium, Chennai","result":"India won by 100 runs","top_scorer":"Yashasvi Jaiswal","top_score":112},
        {"date":"2024-02-19","team1":"Australia","team2":"India","venue":"Perth Stadium","result":"Australia won by 8 wickets","top_scorer":"Cameron Green","top_score":78},
        {"date":"2024-02-24","team1":"India","team2":"Australia","venue":"Narendra Modi Stadium, Ahmedabad","result":"India won by 44 runs","top_scorer":"Virat Kohli","top_score":121},
        {"date":"2024-03-01","team1":"Australia","team2":"India","venue":"Melbourne Cricket Ground","result":"India won by 7 wickets","top_scorer":"Rohit Sharma","top_score":90},
        {"date":"2024-03-06","team1":"India","team2":"Australia","venue":"Wankhede Stadium, Mumbai","result":"Australia won by 3 wickets","top_scorer":"David Warner","top_score":95},
        {"date":"2024-03-11","team1":"Australia","team2":"India","venue":"Sydney Cricket Ground","result":"Australia won by 9 runs","top_scorer":"Steve Smith","top_score":81},
        {"date":"2024-03-16","team1":"India","team2":"Australia","venue":"Feroz Shah Kotla, Delhi","result":"India won by 15 runs","top_scorer":"Shubman Gill","top_score":77},
        {"date":"2024-03-21","team1":"Australia","team2":"India","venue":"Adelaide Oval","result":"Australia won by 4 wickets","top_scorer":"Josh Inglis","top_score":68},
        {"date":"2024-03-26","team1":"India","team2":"Australia","venue":"Eden Gardens, Kolkata","result":"India won by 6 wickets","top_scorer":"Virat Kohli","top_score":88},
        {"date":"2024-03-31","team1":"Australia","team2":"India","venue":"Gabba, Brisbane","result":"Australia won by 2 wickets","top_scorer":"Marnus Labuschagne","top_score":74},
        {"date":"2024-04-05","team1":"India","team2":"Australia","venue":"Rajiv Gandhi Stadium, Hyderabad","result":"India won by 33 runs","top_scorer":"Hardik Pandya","top_score":63},
        {"date":"2024-04-10","team1":"Australia","team2":"India","venue":"Perth Stadium","result":"India won by 5 wickets","top_scorer":"KL Rahul","top_score":85},
        {"date":"2024-04-15","team1":"India","team2":"Australia","venue":"Chinnaswamy Stadium, Bengaluru","result":"India won by 10 wickets","top_scorer":"Rohit Sharma","top_score":115},
        {"date":"2024-04-20","team1":"Australia","team2":"India","venue":"Melbourne Cricket Ground","result":"Australia won by 1 wicket","top_scorer":"Pat Cummins","top_score":49},
        {"date":"2024-04-25","team1":"India","team2":"Australia","venue":"Narendra Modi Stadium, Ahmedabad","result":"Australia won by 17 runs","top_scorer":"Travis Head","top_score":102},
        {"date":"2024-04-30","team1":"Australia","team2":"India","venue":"Sydney Cricket Ground","result":"India won by 4 wickets","top_scorer":"Yashasvi Jaiswal","top_score":94},
        {"date":"2024-05-05","team1":"India","team2":"Australia","venue":"Chepauk Stadium, Chennai","result":"India won by 7 wickets","top_scorer":"Virat Kohli","top_score":78},
        {"date":"2024-05-10","team1":"Australia","team2":"India","venue":"Adelaide Oval","result":"Australia won by 11 runs","top_scorer":"Steve Smith","top_score":96},
        {"date":"2024-05-15","team1":"India","team2":"Australia","venue":"Wankhede Stadium, Mumbai","result":"India won by 2 wickets","top_scorer":"Hardik Pandya","top_score":55},
        {"date":"2024-05-20","team1":"Australia","team2":"India","venue":"Gabba, Brisbane","result":"Australia won by 3 wickets","top_scorer":"David Warner","top_score":73},
    ]

    synthetic_df = pd.DataFrame(synthetic)
    combined = pd.concat([df, synthetic_df], ignore_index=True).drop_duplicates()
    print(f"[✓] Dataset expanded to {len(combined)} rows (real + synthetic).\n")
    return combined


# ── 3. Clean Data ─────────────────────────────────────────────────────────────

def clean_data(df):
    essential = ["date", "team1", "team2", "venue", "result"]
    before = len(df)
    df = df.dropna(subset=essential).reset_index(drop=True)
    after = len(df)
    if before != after:
        print(f"[!] Dropped {before - after} rows with missing values.")

    for col in ["team1", "team2", "venue", "result"]:
        df[col] = df[col].astype(str).str.strip()

    df["top_score"] = pd.to_numeric(df["top_score"], errors="coerce").fillna(0)
    return df


# ── 4. Feature Engineering ────────────────────────────────────────────────────

HOME_GROUNDS = {
    "India": [
        "eden gardens", "wankhede", "chinnaswamy", "chepauk",
        "rajiv gandhi", "feroz shah kotla", "arun jaitley", "narendra modi"
    ],
    "Australia": [
        "melbourne", "sydney", "brisbane", "perth", "adelaide",
        "gabba", "scg", "mcg", "waca", "optus"
    ],
}

def is_home(team, venue):
    venue_lower = venue.lower()
    return int(any(g in venue_lower for g in HOME_GROUNDS.get(team, [])))


def compute_win_rates(df):
    win_counts = {}
    match_counts = {}
    for _, row in df.iterrows():
        t1, t2, result = row["team1"], row["team2"], row["result"].lower()
        t1_won = t1.lower() in result
        for team in [t1, t2]:
            match_counts[team] = match_counts.get(team, 0) + 1
        if t1_won:
            win_counts[t1] = win_counts.get(t1, 0) + 1
        else:
            win_counts[t2] = win_counts.get(t2, 0) + 1
    return {t: win_counts.get(t, 0) / match_counts[t] for t in match_counts}


def build_features(df):
    win_rate = compute_win_rates(df)

    df["team1_won"]       = df.apply(lambda r: int(r["team1"].lower() in r["result"].lower()), axis=1)
    df["is_home_game"]    = df.apply(lambda r: is_home(r["team1"], r["venue"]), axis=1)
    df["team1_win_rate"]  = df["team1"].map(win_rate).fillna(0.5)
    df["team2_win_rate"]  = df["team2"].map(win_rate).fillna(0.5)

    le = LabelEncoder()
    df["venue_encoded"] = le.fit_transform(df["venue"])
    return df


# ── 5. Train & Evaluate ───────────────────────────────────────────────────────

FEATURE_COLS = ["is_home_game", "team1_win_rate", "team2_win_rate", "venue_encoded", "top_score"]

def train_and_evaluate(df):
    X = df[FEATURE_COLS]
    y = df["team1_won"]

    n = len(df)
    cv_folds = min(5, n)  # never use more folds than samples

    if n < 20:
        print(f"[!] Dataset has {n} rows — using {cv_folds}-fold cross-validation.\n")
        model = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42, class_weight="balanced")
        cv_acc = cross_val_score(model, X, y, cv=cv_folds, scoring="accuracy")
        cv_f1  = cross_val_score(model, X, y, cv=cv_folds, scoring="f1_weighted")
        print(f"  Cross-val Accuracy : {cv_acc.mean():.2f}  (±{cv_acc.std():.2f})")
        print(f"  Cross-val F1 Score : {cv_f1.mean():.2f}  (±{cv_f1.std():.2f})")
        model.fit(X, y)
        return model

    # Standard train/test split for larger datasets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, class_weight="balanced")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    cm  = confusion_matrix(y_test, y_pred)

    print("=" * 50)
    print("  MODEL EVALUATION RESULTS")
    print("=" * 50)
    print(f"  Algorithm  : Random Forest Classifier")
    print(f"  Train size : {len(X_train)}   Test size: {len(X_test)}")
    print(f"  Accuracy   : {acc:.4f}  ({acc*100:.1f}%)")
    print(f"  F1 Score   : {f1:.4f}")
    print(f"\n  Confusion Matrix (rows=actual, cols=predicted):\n  {cm}")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Team2 Won","Team1 Won"], zero_division=0))

    importances = pd.Series(model.feature_importances_, index=FEATURE_COLS)
    print("  Feature Importances:")
    for feat, imp in importances.sort_values(ascending=False).items():
        bar = "█" * int(imp * 40)
        print(f"    {feat:<20} {imp:.4f}  {bar}")
    print("=" * 50)
    return model


# ── 6. Predict a New Match ────────────────────────────────────────────────────

def predict_match(model, df, team1, team2, venue, top_score=50):
    win_rate = compute_win_rates(df)
    sample = pd.DataFrame([{
        "is_home_game":   is_home(team1, venue),
        "team1_win_rate": win_rate.get(team1, 0.5),
        "team2_win_rate": win_rate.get(team2, 0.5),
        "venue_encoded":  0,
        "top_score":      top_score,
    }])
    pred   = model.predict(sample)[0]
    proba  = model.predict_proba(sample)[0]
    winner = team1 if pred == 1 else team2
    print(f"\n  Prediction: {winner} wins  (confidence: {max(proba)*100:.1f}%)")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    df = load_data("match_data.csv")
    df = clean_data(df)
    df = expand_dataset(df, target_size=30)   # pads with synthetic data if needed
    df = build_features(df)

    print(f"  Features ready. Sample:\n{df[FEATURE_COLS + ['team1_won']].head()}\n")

    model = train_and_evaluate(df)

    print("\n--- Demo Prediction ---")
    predict_match(model, df, "India", "Australia", "Wankhede Stadium, Mumbai", top_score=95)


if __name__ == "__main__":
    main()
