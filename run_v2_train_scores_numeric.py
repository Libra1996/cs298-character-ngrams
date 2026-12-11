"""Train and test scores of the numeric LR, RF, and ensemble on the 78 flow columns, seed-42 stratified split."""
import os
import re
import sys

import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(ROOT, "results_numeric_baseline.csv")
OUT = os.path.join(ROOT, "results_v2_train_scores_numeric.csv")
TOL = 1e-6


def preprocess_text(text, stemmer, stop):
    tokens = re.findall(r"\b\w+\b", str(text).lower())
    return " ".join(stemmer.stem(w) for w in tokens if w not in stop)


def load():
    df = pd.read_csv(os.path.join(ROOT, "02-14-2018.csv"))
    df = df.drop_duplicates().dropna()
    df["y"] = df["Label"].apply(lambda x: 0 if x == "Benign" else 1)
    dst = np.where(df["Dst Port"] < 1024, "wellknown", "dynamic")
    raw = (
        "dst_" + pd.Series(dst, index=df.index)
        + " proto_" + df["Protocol"].astype(str)
        + " dur_" + df["Flow Duration"].astype(str)
        + " fwd_" + df["Tot Fwd Pkts"].astype(str)
        + " bwd_" + df["Tot Bwd Pkts"].astype(str)
    )
    stemmer = PorterStemmer()
    stop = set(stopwords.words("english"))
    df["log_text"] = raw.map(lambda t: preprocess_text(t, stemmer, stop))
    return df.drop_duplicates(subset=["log_text", "y"])


def models():
    return (
        ("Logistic Regression", LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)),
        ("Random Forest", RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1, random_state=42)),
        (
            "Soft-Voting Ensemble",
            VotingClassifier(
                estimators=[
                    ("lr", LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)),
                    ("rf", RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1, random_state=42)),
                ],
                voting="soft",
            ),
        ),
    )


def scores(model, X, y):
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return accuracy_score(y, pred), f1_score(y, pred, average="macro"), roc_auc_score(y, proba)


def main():
    df = load()
    num_cols = [c for c in df.columns if c not in ("Timestamp", "Label", "y", "log_text")]
    X = df[num_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    X_train, X_test, y_train, y_test = train_test_split(X, df["y"], test_size=0.3, stratify=df["y"], random_state=42)
    imp = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(imp.fit_transform(X_train))
    Xte = scaler.transform(imp.transform(X_test))
    print("numeric_features", Xtr.shape[1], "train", Xtr.shape[0], "test", Xte.shape[0], flush=True)
    ref = pd.read_csv(REF).set_index("Model")
    rows = []
    ok = True
    for name, model in models():
        model.fit(Xtr, y_train)
        tr = scores(model, Xtr, y_train)
        te = scores(model, Xte, y_test)
        row = {
            "model": name,
            "train_accuracy": tr[0],
            "train_macro_f1": tr[1],
            "train_auc": tr[2],
            "test_accuracy": te[0],
            "test_macro_f1": te[1],
            "test_auc": te[2],
            "n_train": len(y_train),
            "n_test": len(y_test),
        }
        r = ref.loc[name]
        good = (
            abs(te[0] - r["Accuracy"]) <= TOL
            and abs(te[1] - r["F1_macro"]) <= TOL
            and abs(te[2] - r["AUC"]) <= TOL
        )
        ok &= good
        rows.append(row)
        print(row, "OK" if good else "FAIL", flush=True)
    if not ok:
        sys.exit("validation failed, nothing written")
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
