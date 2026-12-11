"""FTP-family hold-out, exact-duration text models: FTP strings and flows detected at 0.5 and at the 1% FPR limit."""
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

from ids2018_time import displayed_hour, parse_ids2018_timestamp

ROOT = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(ROOT, "results_issue2_family_split.csv")
OUT = os.path.join(ROOT, "results_v2_family_flow_weighted.csv")
TOL = 1e-6


def preprocess_text(text, stemmer, stop):
    tokens = re.findall(r"\b\w+\b", str(text).lower())
    return " ".join(stemmer.stem(w) for w in tokens if w not in stop)


def threshold_at_fpr(y, proba, max_fpr=0.01):
    fpr, tpr, thr = roc_curve(y, proba)
    ok = np.where(fpr <= max_fpr + 1e-12)[0]
    i = ok[-1]
    return thr[i], float(tpr[i]), float(fpr[i])


def fit_pair(Xtr, ytr, Xte):
    lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1, random_state=42)
    lr.fit(Xtr, ytr)
    rf.fit(Xtr, ytr)
    p_lr = lr.predict_proba(Xte)[:, 1]
    p_rf = rf.predict_proba(Xte)[:, 1]
    return {
        "Logistic Regression": p_lr,
        "Random Forest": p_rf,
        "Soft-Voting Ensemble": (p_lr + p_rf) / 2.0,
    }


def text_matrices(train, test):
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=10000)
    char = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=10000)
    Xtr_w = word.fit_transform(train["log_text"])
    Xte_w = word.transform(test["log_text"])
    Xtr_c = char.fit_transform(train["log_text"])
    Xte_c = char.transform(test["log_text"])
    ztr = csr_matrix((len(train), 5))
    zte = csr_matrix((len(test), 5))
    return {
        "Lexical-Word": (Xtr_w, Xte_w),
        "Structural-Char": (Xtr_c, Xte_c),
        "Semantic-Entity": (ztr, zte),
        "Hybrid-Robust": (hstack([Xtr_c, ztr]), hstack([Xte_c, zte])),
    }


def load():
    df = pd.read_csv(os.path.join(ROOT, "02-14-2018.csv"))
    df = df.drop_duplicates().dropna()
    df["ts"] = parse_ids2018_timestamp(df["Timestamp"])
    df["source_hour"] = displayed_hour(df["Timestamp"])
    df = df[df["ts"] >= "2018-01-01"].copy()
    df["y"] = (df["Label"] != "Benign").astype(int)
    dst = np.where(df["Dst Port"].to_numpy() < 1024, "wellknown", "dynamic")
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
    return df


def main():
    t0 = time.perf_counter()
    df = load()
    print(f"loaded {len(df)} in {time.perf_counter() - t0:.1f}s", flush=True)
    train_raw = df[df["source_hour"] < 10]
    test_raw = df[df["source_hour"] >= 10]
    train = train_raw.drop_duplicates(subset=["log_text", "y"])
    test = test_raw.drop_duplicates(subset=["log_text", "y"])
    flows = test_raw.groupby(["log_text", "y"]).size()
    w = flows.reindex(pd.MultiIndex.from_frame(test[["log_text", "y"]])).to_numpy()
    y = test["y"].to_numpy()
    print("test attack labels raw", test_raw.loc[test_raw["y"] == 1, "Label"].value_counts().to_dict(), flush=True)
    print("test attack labels dedup", test.loc[test["y"] == 1, "Label"].value_counts().to_dict(), flush=True)
    print(
        f"train {len(train)} atk {int(train['y'].sum())} test {len(test)} atk {int(y.sum())} "
        f"test flows {len(test_raw)} weight sum {int(w.sum())} attack flows {int(w[y == 1].sum())} "
        f"benign flows {int(w[y == 0].sum())}",
        flush=True,
    )
    ref = pd.read_csv(REF)
    ref = ref[ref["split"] == "forward10_text"]
    rows = []
    ok = True
    for config, (A, B) in text_matrices(train, test).items():
        ts = time.perf_counter()
        probas = fit_pair(A, train["y"].to_numpy(), B)
        for name, proba in probas.items():
            hit05 = (proba >= 0.5) & (y == 1)
            thr, tpr, fpr = threshold_at_fpr(y, proba)
            hit1 = (proba >= thr) & (y == 1)
            row = {
                "feature": config,
                "model": name,
                "strings_detected_at_0.5": int(hit05.sum()),
                "strings_detected_at_1pct_fpr": int(hit1.sum()),
                "flows_detected_at_0.5": int(w[hit05].sum()),
                "flows_detected_at_1pct_fpr": int(w[hit1].sum()),
                "ftp_strings_total": int(y.sum()),
                "ftp_flows_total": int(w[y == 1].sum()),
            }
            rows.append(row)
            auc = float(roc_auc_score(y, proba))
            m = ref[(ref["config"] == config) & (ref["model"] == name)].iloc[0]
            d05 = row["strings_detected_at_0.5"] - int(m["caught_at_0.5"])
            d1 = abs(row["strings_detected_at_1pct_fpr"] / row["ftp_strings_total"] - m["recall_at_fpr_0.01"])
            dtpr = abs(tpr - m["recall_at_fpr_0.01"])
            dauc = abs(auc - m["auc"])
            good = d05 == 0 and d1 <= TOL and dtpr <= TOL and dauc <= TOL
            ok &= good
            benign_flow_fpr = float(w[(proba >= thr) & (y == 0)].sum() / w[y == 0].sum())
            print(
                f"{config} {name} {row} thr {thr:.6g} string_fpr {fpr:.6f} benign_flow_fpr {benign_flow_fpr:.6f} "
                f"ref05 {int(m['caught_at_0.5'])} ref1pct {m['recall_at_fpr_0.01'] * 53:.2f} "
                f"auc {auc:.6f} ref_auc {m['auc']:.6f} {'OK' if good else 'FAIL'}",
                flush=True,
            )
        print(f"{config} done in {time.perf_counter() - ts:.1f}s", flush=True)
    if not ok:
        sys.exit("validation failed, nothing written")
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"elapsed {time.perf_counter() - t0:.1f}s")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
