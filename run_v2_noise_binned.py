"""Test-string noise on exact and binned duration text, full routine and each pass alone."""
import os
import random
import string
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from run_grouped_seeds import load_dedup
from run_v2_grouped_binned import binned_frame

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "results_v2_noise_binned.csv")
SEEDS = (42, 7, 13, 21, 99)
RATES = (0.0, 0.05, 0.10, 0.20)
ALPHANUM = string.ascii_lowercase + string.digits
TOL = 1e-6


def apply_operational_noise(text, rate, rng):
    if rate <= 0 or not text:
        return text
    out = []
    for ch in text:
        if rng.random() < rate:
            op = rng.choice(("sub", "del", "ins"))
            if op == "sub":
                out.append(rng.choice(ALPHANUM))
            elif op == "del":
                continue
            else:
                out.append(ch)
                out.append(rng.choice(ALPHANUM))
        else:
            out.append(ch)
    s = "".join(out)
    delim_out = []
    for ch in s:
        if ch in (" ", "_") and rng.random() < rate:
            delim_out.append(rng.choice((" ", "  ", "_", "-")))
        else:
            delim_out.append(ch)
    s = "".join(delim_out)
    frag = []
    for i, ch in enumerate(s):
        frag.append(ch)
        if ch.isalnum() and i + 1 < len(s) and s[i + 1].isalnum() and rng.random() < rate:
            frag.append(" ")
    return "".join(frag)


def typo_pass(text, rate, rng):
    out = []
    n = 0
    for ch in text:
        if rng.random() < rate:
            op = rng.choice(("sub", "del", "ins"))
            if op == "sub":
                repl = rng.choice(ALPHANUM)
                out.append(repl)
                n += int(repl != ch)
            elif op == "del":
                n += 1
            else:
                out.append(ch)
                out.append(rng.choice(ALPHANUM))
                n += 1
        else:
            out.append(ch)
    return "".join(out), n


def delimiter_pass(text, rate, rng):
    out = []
    n = 0
    for ch in text:
        if ch in (" ", "_") and rng.random() < rate:
            repl = rng.choice((" ", "  ", "_", "-"))
            out.append(repl)
            n += int(repl != ch)
        else:
            out.append(ch)
    return "".join(out), n


def spacing_pass(text, rate, rng):
    out = []
    n = 0
    for i, ch in enumerate(text):
        out.append(ch)
        if ch.isalnum() and i + 1 < len(text) and text[i + 1].isalnum() and rng.random() < rate:
            out.append(" ")
            n += 1
    return "".join(out), n


CONDITIONS = {
    "full": (typo_pass, delimiter_pass, spacing_pass),
    "typo": (typo_pass,),
    "delimiter": (delimiter_pass,),
    "spacing": (spacing_pass,),
}


def corrupt(texts, rate, seed, passes):
    if rate <= 0:
        return list(texts), 0.0
    rng = random.Random(seed)
    out = []
    edits = 0
    for text in texts:
        if text:
            for p in passes:
                text, k = p(text, rate, rng)
                edits += k
        out.append(text)
    return out, edits / len(texts)


def make_models(names):
    lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    ens = VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)),
            ("rf", RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1, random_state=42)),
        ],
        voting="soft",
    )
    models = {"Logistic Regression": lr, "Soft-Voting Ensemble": ens}
    return {k: models[k] for k in names}


def score(model, X, y):
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "auc": float(roc_auc_score(y, proba)),
        "attack_recall": float(recall_score(y, pred, zero_division=0)),
        "attack_precision": float(precision_score(y, pred, zero_division=0)),
    }


def run_seed(frame, seed, durations, rows):
    X_train, X_test, y_train, y_test = train_test_split(
        frame["log_text"], frame["y"], test_size=0.3, stratify=frame["y"], random_state=seed
    )
    ytr = y_train.to_numpy()
    yte = y_test.to_numpy()
    names = ["Logistic Regression", "Soft-Voting Ensemble"] if seed == 42 else ["Logistic Regression"]
    conditions = list(CONDITIONS) if seed == 42 else ["full"]
    for duration in durations:
        col = "log_text" if duration == "exact" else "binned"
        train_text = frame.loc[X_train.index, col].tolist()
        test_text = frame.loc[X_test.index, col].tolist()
        vecs = {
            "Lexical-Word": TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=10000),
            "Structural-Char": TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=10000),
        }
        fitted = {}
        for feature, vec in vecs.items():
            Xtr = vec.fit_transform(train_text)
            for name, model in make_models(names).items():
                t = time.perf_counter()
                model.fit(Xtr, ytr)
                fitted[(feature, name)] = model
                print(f"seed {seed} {duration} {feature} {name} fit {time.perf_counter() - t:.1f}s", flush=True)
        for condition in conditions:
            for rate in RATES:
                noisy, edits = corrupt(test_text, rate, seed, CONDITIONS[condition])
                if condition == "full" and rate > 0:
                    rng = random.Random(seed)
                    ref = [apply_operational_noise(t, rate, rng) for t in test_text]
                    if ref != noisy:
                        sys.exit(f"pass split differs from apply_operational_noise: seed {seed} {duration} rate {rate}")
                for feature, vec in vecs.items():
                    Xte = vec.transform(noisy)
                    for name in names:
                        if condition != "full" and name != "Logistic Regression":
                            continue
                        row = {
                            "seed": seed,
                            "duration": duration,
                            "feature": feature,
                            "model": name,
                            "condition": condition,
                            "rate": rate,
                        }
                        row.update(score(fitted[(feature, name)], Xte, yte))
                        row["mean_edits"] = edits
                        rows.append(row)
                        print(
                            f"seed {seed} {duration} {feature} {name} {condition} {rate:.2f} "
                            f"F1 {row['macro_f1']:.4f} edits {edits:.3f}",
                            flush=True,
                        )
        pd.DataFrame(rows).to_csv(OUT, index=False)


def check_exact(rows, seed):
    new = pd.DataFrame(rows)
    new = new[(new["seed"] == seed) & (new["duration"] == "exact") & (new["condition"] == "full")]
    ref = pd.read_csv(os.path.join(ROOT, "results_multiseed_noise.csv"))
    ref = ref[ref["Seed"] == seed]
    pairs = []
    for _, r in new.iterrows():
        m = ref[(ref["Feature Config"] == r["feature"]) & (ref["Model"] == r["model"]) & (np.isclose(ref["Noise Rate"], r["rate"]))]
        if len(m) != 1:
            pairs.append((r["feature"], r["model"], r["rate"], "multiseed", None))
            continue
        d = max(abs(r["accuracy"] - m["Accuracy"].iloc[0]), abs(r["macro_f1"] - m["F1_macro"].iloc[0]), abs(r["auc"] - m["AUC"].iloc[0]))
        pairs.append((r["feature"], r["model"], r["rate"], "multiseed", d))
    if seed == 42:
        s6 = pd.read_csv(os.path.join(ROOT, "results_step6_noise_robustness.csv"))
        s6["feature"] = s6["Feature Config"].str.split(" ").str[0]
        for _, r in new.iterrows():
            m = s6[(s6["feature"] == r["feature"]) & (s6["Model"] == r["model"]) & (np.isclose(s6["Noise Rate"], r["rate"]))]
            if len(m) != 1:
                pairs.append((r["feature"], r["model"], r["rate"], "step6", None))
                continue
            d = max(abs(r["accuracy"] - m["Accuracy"].iloc[0]), abs(r["macro_f1"] - m["F1 (macro)"].iloc[0]), abs(r["auc"] - m["AUC-ROC"].iloc[0]))
            pairs.append((r["feature"], r["model"], r["rate"], "step6", d))
        ec = pd.read_csv(os.path.join(ROOT, "results_noise_edit_counts.csv"))
        for _, e in ec.iterrows():
            m = new[np.isclose(new["rate"], e["rate"])]
            pairs.append(("edits", "", e["rate"], "edit_counts", abs(m["mean_edits"].iloc[0] - e["mean_edits"])))
    ok = True
    for p in pairs:
        good = p[4] is not None and p[4] <= TOL
        ok &= good
        print("check", seed, p[0], p[1], p[2], p[3], p[4], "OK" if good else "FAIL", flush=True)
    return ok


def check_binned_clean(rows):
    new = pd.DataFrame(rows)
    new = new[(new["seed"] == 42) & (new["duration"] == "binned") & (new["feature"] == "Lexical-Word") & (new["condition"] == "full") & (new["rate"] == 0)]
    ref = pd.read_csv(os.path.join(ROOT, "results_word_duration_bins.csv"))
    ok = True
    for _, r in new.iterrows():
        m = ref[ref["Model"] == r["model"]]
        d = max(abs(r["accuracy"] - m["Accuracy"].iloc[0]), abs(r["macro_f1"] - m["F1_macro"].iloc[0]), abs(r["auc"] - m["AUC"].iloc[0]))
        good = d <= TOL
        ok &= good
        print("check binned clean", r["model"], d, "OK" if good else "FAIL", flush=True)
    return ok


def main():
    t0 = time.perf_counter()
    dedup = load_dedup()
    frame = binned_frame(dedup)
    frame = frame.rename(columns={"log_text": "binned"})
    frame["log_text"] = dedup["log_text"]
    rows = []
    for seed in SEEDS:
        ts = time.perf_counter()
        run_seed(frame, seed, ["exact"], rows)
        if not check_exact(rows, seed):
            sys.exit(f"exact-duration validation failed at seed {seed}")
        run_seed(frame, seed, ["binned"], rows)
        if seed == 42 and not check_binned_clean(rows):
            sys.exit("binned clean validation failed")
        print(f"seed {seed} done in {time.perf_counter() - ts:.1f}s", flush=True)
    print(f"elapsed {time.perf_counter() - t0:.1f}s")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
