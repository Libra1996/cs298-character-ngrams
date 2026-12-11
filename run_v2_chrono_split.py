"""Chronological 70/30 split inside the FTP and SSH attack windows, restored timestamps."""
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve

from ids2018_time import displayed_hour, parse_ids2018_timestamp

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "results_v2_chrono_split.csv")
TRAIN_FRAC = 0.7
FAMILIES = {"ftp": "FTP-BruteForce", "ssh": "SSH-Bruteforce"}
TRAIN_HOURS = {1, 2, 10}
TEST_HOURS = {3, 4, 5, 8, 9, 11, 12}
EXPECTED = {
    "forward_train_flows": 479153,
    "forward_train_attacks": 117322,
    "forward_test_flows": 341512,
    "forward_test_attacks": 39346,
    "forward_train_strings": 291102,
    "forward_test_strings": 169408,
    "forward_shared_strings": 17427,
    "hour_train_strings": 188261,
    "hour_train_attack_strings": 55525,
    "hour_test_strings": 276087,
    "hour_test_attack_strings": 32166,
}


def make_models():
    return {
        "Logistic Regression": LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=10, n_jobs=-1, random_state=42
        ),
        "Soft-Voting Ensemble": VotingClassifier(
            estimators=[
                ("lr", LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)),
                (
                    "rf",
                    RandomForestClassifier(
                        n_estimators=100, max_depth=10, n_jobs=-1, random_state=42
                    ),
                ),
            ],
            voting="soft",
        ),
    }


def preprocess_text(text, stemmer, stop):
    tokens = re.findall(r"\b\w+\b", str(text).lower())
    return " ".join(stemmer.stem(w) for w in tokens if w not in stop)


def load():
    df = pd.read_csv(os.path.join(ROOT, "02-14-2018.csv"))
    df = df.drop_duplicates().dropna()
    df["ts"] = parse_ids2018_timestamp(df["Timestamp"])
    df["source_hour"] = displayed_hour(df["Timestamp"])
    n_bad = int((df["ts"] < "2018-01-01").sum())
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
    return df, n_bad


def check_old_splits(df):
    tr = df[df["source_hour"] < 10]
    te = df[df["source_hour"] >= 10]
    tr_t = tr.drop_duplicates(subset=["log_text", "y"])
    te_t = te.drop_duplicates(subset=["log_text", "y"])
    h_tr = df[df["source_hour"].isin(TRAIN_HOURS)].drop_duplicates(subset=["log_text", "y"])
    h_te = df[df["source_hour"].isin(TEST_HOURS)].drop_duplicates(subset=["log_text", "y"])
    got = {
        "forward_train_flows": len(tr),
        "forward_train_attacks": int(tr["y"].sum()),
        "forward_test_flows": len(te),
        "forward_test_attacks": int(te["y"].sum()),
        "forward_train_strings": len(tr_t),
        "forward_test_strings": len(te_t),
        "forward_shared_strings": len(set(tr_t["log_text"]) & set(te_t["log_text"])),
        "hour_train_strings": len(h_tr),
        "hour_train_attack_strings": int(h_tr["y"].sum()),
        "hour_test_strings": len(h_te),
        "hour_test_attack_strings": int(h_te["y"].sum()),
    }
    ok = True
    for k, v in EXPECTED.items():
        good = got[k] == v
        ok &= good
        print("check", k, got[k], v, "OK" if good else "FAIL", flush=True)
    return ok


def window_split(df):
    parts_tr = []
    parts_te = []
    meta = {}
    for fam, label in FAMILIES.items():
        atk = df.loc[df["Label"] == label, "ts"]
        lo, hi = atk.min(), atk.max()
        win = df[(df["ts"] >= lo) & (df["ts"] <= hi)].sort_values("ts", kind="stable")
        cut = win["ts"].iloc[int(np.floor(TRAIN_FRAC * len(win)))]
        tr = win[win["ts"] < cut]
        te = win[win["ts"] >= cut]
        parts_tr.append(tr)
        parts_te.append(te)
        meta[fam] = (lo, hi, cut, tr, te)
        print(
            f"{fam} window {lo} .. {hi} cut {cut} flows {len(win)} "
            f"train {len(tr)} ({len(tr) / len(win):.4f}) test {len(te)} "
            f"other labels in window {win.loc[(win['y'] == 1) & (win['Label'] != label), 'Label'].value_counts().to_dict()}",
            flush=True,
        )
    return pd.concat(parts_tr), pd.concat(parts_te), meta


def threshold_at_fpr(y, proba, max_fpr=0.01):
    fpr, tpr, thr = roc_curve(y, proba)
    ok = np.where(fpr <= max_fpr + 1e-12)[0]
    i = ok[-1]
    return thr[i], float(fpr[i])


def main():
    t0 = time.perf_counter()
    df, n_bad = load()
    print(f"loaded {len(df)} dropped_1970 {n_bad} in {time.perf_counter() - t0:.1f}s", flush=True)
    for label, g in df.groupby("Label"):
        print(f"{label} {len(g)} restored {g['ts'].min()} .. {g['ts'].max()}", flush=True)
    if not check_old_splits(df):
        sys.exit("old split sizes not reproduced, stopping")
    train_raw, test_raw, meta = window_split(df)
    train = train_raw.drop_duplicates(subset=["log_text", "y"])
    test = test_raw.drop_duplicates(subset=["log_text", "y"])
    ytr = train["y"].to_numpy()
    yte = test["y"].to_numpy()
    tr_pairs = set(zip(train["log_text"], train["y"]))
    tr_texts = set(train["log_text"])
    info = {
        "n_train_flows": len(train_raw),
        "n_test_flows": len(test_raw),
        "n_train_strings": len(train),
        "n_test_strings": len(test),
        "n_train_attack_strings": int(ytr.sum()),
        "n_test_attack_strings": int(yte.sum()),
        "n_test_benign_strings": int((yte == 0).sum()),
    }
    fam_test = {}
    for fam, label in FAMILIES.items():
        lo, hi, cut, wtr, wte = meta[fam]
        tr_f = train_raw[train_raw["Label"] == label]
        te_f = test_raw[test_raw["Label"] == label]
        te_strings = set(te_f["log_text"])
        info[f"{fam}_window_start"] = str(lo)
        info[f"{fam}_window_end"] = str(hi)
        info[f"{fam}_cut"] = str(cut)
        info[f"{fam}_train_flows"] = len(tr_f)
        info[f"{fam}_test_flows"] = len(te_f)
        info[f"{fam}_train_benign_flows"] = int((wtr["y"] == 0).sum())
        info[f"{fam}_test_benign_flows"] = int((wte["y"] == 0).sum())
        info[f"{fam}_train_strings"] = int(tr_f["log_text"].nunique())
        info[f"{fam}_test_strings"] = len(te_strings)
        info[f"{fam}_test_strings_in_train_as_attack"] = sum((t, 1) in tr_pairs for t in te_strings)
        info[f"{fam}_test_strings_in_train_any_label"] = sum(t in tr_texts for t in te_strings)
        info[f"{fam}_test_flows_string_in_train_as_attack"] = int(te_f["log_text"].map(lambda t: (t, 1) in tr_pairs).sum())
        fam_test[fam] = te_f
    for k, v in info.items():
        print(k, v, flush=True)
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=10000)
    char = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=10000)
    Xtr_w, Xte_w = word.fit_transform(train["log_text"]), word.transform(test["log_text"])
    Xtr_c, Xte_c = char.fit_transform(train["log_text"]), char.transform(test["log_text"])
    ztr, zte = csr_matrix((len(train), 5)), csr_matrix((len(test), 5))
    configs = {
        "Lexical-Word": (Xtr_w, Xte_w),
        "Structural-Char": (Xtr_c, Xte_c),
        "Semantic-Entity": (ztr, zte),
        "Hybrid-Robust": (hstack([Xtr_c, ztr]), hstack([Xte_c, zte])),
    }
    rows = []
    for config, (A, B) in configs.items():
        for name, model in make_models().items():
            ts = time.perf_counter()
            model.fit(A, ytr)
            pred = model.predict(B)
            proba = model.predict_proba(B)[:, 1]
            thr, sfpr = threshold_at_fpr(yte, proba)
            score = pd.Series(proba, index=pd.MultiIndex.from_frame(test[["log_text", "y"]]))
            row = {
                "feature": config,
                "model": name,
                "accuracy": float(accuracy_score(yte, pred)),
                "macro_f1": float(f1_score(yte, pred, average="macro", zero_division=0)),
                "auc": float(roc_auc_score(yte, proba)),
                "threshold_1pct_fpr": float(thr),
                "benign_string_fpr_at_threshold": sfpr,
                "attack_strings_detected_at_0.5": int(((proba >= 0.5) & (yte == 1)).sum()),
                "attack_strings_detected_at_1pct_fpr": int(((proba >= thr) & (yte == 1)).sum()),
            }
            for fam, te_f in fam_test.items():
                p = score.reindex(pd.MultiIndex.from_arrays([te_f["log_text"], te_f["y"]])).to_numpy()
                s = pd.DataFrame({"t": te_f["log_text"].to_numpy(), "p": p}).drop_duplicates("t")
                row[f"{fam}_strings_detected_at_0.5"] = int((s["p"] >= 0.5).sum())
                row[f"{fam}_strings_detected_at_1pct_fpr"] = int((s["p"] >= thr).sum())
                row[f"{fam}_flows_detected_at_0.5"] = int((p >= 0.5).sum())
                row[f"{fam}_flows_detected_at_1pct_fpr"] = int((p >= thr).sum())
            row.update(info)
            rows.append(row)
            print(
                f"{config} {name} F1 {row['macro_f1']:.4f} AUC {row['auc']:.4f} "
                f"ftp str {row['ftp_strings_detected_at_0.5']}/{row['ftp_strings_detected_at_1pct_fpr']} of {info['ftp_test_strings']} "
                f"flows {row['ftp_flows_detected_at_0.5']}/{row['ftp_flows_detected_at_1pct_fpr']} of {info['ftp_test_flows']} | "
                f"ssh str {row['ssh_strings_detected_at_0.5']}/{row['ssh_strings_detected_at_1pct_fpr']} of {info['ssh_test_strings']} "
                f"flows {row['ssh_flows_detected_at_0.5']}/{row['ssh_flows_detected_at_1pct_fpr']} of {info['ssh_test_flows']} "
                f"{time.perf_counter() - ts:.1f}s",
                flush=True,
            )
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"elapsed {time.perf_counter() - t0:.1f}s")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
