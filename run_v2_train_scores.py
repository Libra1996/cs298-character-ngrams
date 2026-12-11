"""Train and test scores for the seed-42 IDS2018 and CTI ablations and the grouped split."""
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from run_grouped_seeds import SEEDS, grouped_split, load_dedup

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "results_v2_train_scores.csv")
TOL = 1e-6
IOC = {
    "IPV4", "URL", "DOMAIN", "MD5", "SHA1", "SHA2", "FILEPATH", "REGISTRYKEY",
    "EMAIL", "malware", "vulnerability", "threat-actor", "attack-pattern",
    "campaign", "tools",
}
ENTITY_PATTERNS = {
    "count_ip": re.compile(
        r"(?<!\d)(?:(?:25[0-5]|2[0-4]\d|[01]?\d?\d)\.){3}"
        r"(?:25[0-5]|2[0-4]\d|[01]?\d?\d)(?!\d)"
    ),
    "count_url": re.compile(
        r"(?:https?://|www\.)[^\s]+|(?:[a-z0-9-]+\.)+(?:com|net|org|io|edu|gov)(?:/[^\s]*)?",
        re.IGNORECASE,
    ),
    "count_cve": re.compile(r"CVE-\d{4}-\d{4,7}", re.IGNORECASE),
    "count_hash": re.compile(r"\b[a-fA-F0-9]{32}\b|\b[a-fA-F0-9]{40}\b|\b[a-fA-F0-9]{64}\b"),
    "count_path": re.compile(
        r"(?:[A-Za-z]:\\(?:[^\s\\/:*?\"<>|\r\n]+\\)*[^\s\\/:*?\"<>|\r\n]+)"
        r"|(?:/(?:(?:etc|var|usr|home|tmp|opt|bin|sbin)/|\S+/)+)\S+"
    ),
}
FEATURE_COLS = list(ENTITY_PATTERNS.keys())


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


def entity_matrix(texts):
    rows = [{name: len(pat.findall(text)) for name, pat in ENTITY_PATTERNS.items()} for text in texts]
    return pd.DataFrame(rows)[FEATURE_COLS]


def gold(entity_labels):
    if entity_labels is None or (isinstance(entity_labels, float) and np.isnan(entity_labels)):
        return 0
    labels = set(str(entity_labels).split("|")) - {""}
    return int(len(labels & IOC) > 0)


def evaluate(model, X, y):
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return (
        float(f1_score(y, pred, average="macro", zero_division=0)),
        float(accuracy_score(y, pred)),
        float(roc_auc_score(y, proba)),
    )


def fit_rows(dataset, split, seed, feature, Xtr, Xte, ytr, yte, models, rows):
    for name, model in models.items():
        t = time.perf_counter()
        model.fit(Xtr, ytr)
        tr = evaluate(model, Xtr, ytr)
        te = evaluate(model, Xte, yte)
        rows.append({
            "dataset": dataset,
            "split": split,
            "seed": seed,
            "model": name,
            "feature": feature,
            "train_macro_f1": tr[0],
            "test_macro_f1": te[0],
            "train_accuracy": tr[1],
            "test_accuracy": te[1],
            "train_auc": tr[2],
            "test_auc": te[2],
            "n_train": int(Xtr.shape[0]),
            "n_test": int(Xte.shape[0]),
        })
        print(
            f"{dataset} {split} {seed} {feature} {name} train F1 {tr[0]:.4f} test F1 {te[0]:.4f} "
            f"{time.perf_counter() - t:.1f}s",
            flush=True,
        )


def ids_random(dedup, rows):
    X_train, X_test, y_train, y_test = train_test_split(
        dedup["log_text"], dedup["y"], test_size=0.3, stratify=dedup["y"], random_state=42
    )
    ytr = y_train.to_numpy()
    yte = y_test.to_numpy()
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=10000)
    char = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=10000)
    Xtr_w = word.fit_transform(X_train.tolist())
    Xte_w = word.transform(X_test.tolist())
    Xtr_c = char.fit_transform(X_train.tolist())
    Xte_c = char.transform(X_test.tolist())
    ztr = csr_matrix((Xtr_w.shape[0], 5))
    zte = csr_matrix((Xte_w.shape[0], 5))
    for feature, Xtr, Xte in (
        ("Lexical-Word", Xtr_w, Xte_w),
        ("Structural-Char", Xtr_c, Xte_c),
        ("Semantic-Entity", ztr, zte),
        ("Hybrid-Robust", hstack([Xtr_c, ztr]).tocsr(), hstack([Xte_c, zte]).tocsr()),
    ):
        fit_rows("IDS2018", "random", 42, feature, Xtr, Xte, ytr, yte, make_models(), rows)


def cti_random(rows):
    cti = pd.read_csv(os.path.join(ROOT, "data", "cti", "cyber_threat_intelligence.csv"))
    cti["text"] = cti["text"].fillna("").astype(str)
    cti["y"] = cti["entity_labels"].apply(gold)
    Xtr_t, Xte_t, ytr, yte = train_test_split(
        cti["text"], cti["y"], test_size=0.3, stratify=cti["y"], random_state=42
    )
    Xtr_t = Xtr_t.tolist()
    Xte_t = Xte_t.tolist()
    ytr = ytr.to_numpy()
    yte = yte.to_numpy()
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=10000)
    char = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=10000)
    Xtr_w = word.fit_transform(Xtr_t)
    Xte_w = word.transform(Xte_t)
    Xtr_c = char.fit_transform(Xtr_t)
    Xte_c = char.transform(Xte_t)
    scaler = StandardScaler(with_mean=True)
    ent_tr = csr_matrix(scaler.fit_transform(entity_matrix(Xtr_t).astype(float)))
    ent_te = csr_matrix(scaler.transform(entity_matrix(Xte_t).astype(float)))
    for feature, Xtr, Xte in (
        ("Lexical-Word", Xtr_w, Xte_w),
        ("Structural-Char", Xtr_c, Xte_c),
        ("Semantic-Entity", ent_tr, ent_te),
        ("Hybrid-Robust", hstack([Xtr_c, ent_tr]).tocsr(), hstack([Xte_c, ent_te]).tocsr()),
    ):
        fit_rows("CTI", "random", 42, feature, Xtr, Xte, ytr, yte, make_models(), rows)


def grouped(dedup, rows):
    drop = {"Timestamp", "Label", "y", "log_text", "key", "attack_name"}
    cols = [c for c in dedup.columns if c not in drop]
    for seed in SEEDS:
        mask = grouped_split(dedup, seed)
        test = dedup.loc[mask]
        train = dedup.loc[~mask]
        ytr = train["y"].to_numpy()
        yte = test["y"].to_numpy()
        for feature, analyzer, ngram in (("Lexical-Word", "word", (1, 2)), ("Structural-Char", "char", (3, 5))):
            vec = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram, max_features=10000)
            Xtr = vec.fit_transform(train["log_text"])
            Xte = vec.transform(test["log_text"])
            lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
            fit_rows("IDS2018", "grouped", seed, feature, Xtr, Xte, ytr, yte, {"Logistic Regression": lr}, rows)
        Xtr = train[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        Xte = test[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        imp = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(imp.fit_transform(Xtr))
        Xte = scaler.transform(imp.transform(Xte))
        rf = RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1, random_state=42)
        fit_rows("IDS2018", "grouped", seed, "Numeric-78", Xtr, Xte, ytr, yte, {"Random Forest": rf}, rows)


def validate(new):
    checks = []
    ms = pd.read_csv(os.path.join(ROOT, "results_multiseed_ablation.csv"))
    ms = ms[ms["Seed"] == 42]
    s5 = pd.read_csv(os.path.join(ROOT, "results_step5_ablation_table.csv"))
    s5["Dataset"] = s5["Dataset"].str.split(" ").str[0]
    s5["Feature Config"] = s5["Feature Config"].str.split(" ").str[0]
    gs = pd.read_csv(os.path.join(ROOT, "results_grouped_seeds.csv"))
    for _, r in new.iterrows():
        got = (r["test_macro_f1"], r["test_accuracy"], r["test_auc"])
        if r["split"] == "random":
            for src, ref, cols in (
                ("multiseed", ms, ("F1_macro", "Accuracy", "AUC")),
                ("step5", s5, ("F1 (macro)", "Accuracy", "AUC-ROC")),
            ):
                m = ref[(ref["Dataset"] == r["dataset"]) & (ref["Feature Config"] == r["feature"]) & (ref["Model"] == r["model"])]
                d = max(abs(g - m[c].iloc[0]) for g, c in zip(got, cols)) if len(m) == 1 else None
                checks.append((r["dataset"], r["split"], r["seed"], r["feature"], r["model"], src, d))
        else:
            m = gs[(gs["seed"] == r["seed"]) & (gs["feature"] == r["feature"]) & (gs["model"] == r["model"])]
            d = max(abs(g - m[c].iloc[0]) for g, c in zip(got, ("f1_macro", "accuracy", "auc"))) if len(m) == 1 else None
            ok_n = len(m) == 1 and int(m["n_train"].iloc[0]) == r["n_train"] and int(m["n_test"].iloc[0]) == r["n_test"]
            checks.append((r["dataset"], r["split"], r["seed"], r["feature"], r["model"], "grouped_seeds", d if ok_n else None))
    ok = True
    for c in checks:
        good = c[6] is not None and c[6] <= TOL
        ok &= good
        print("check", *c, "OK" if good else "FAIL", flush=True)
    print("checks", len(checks), "all ok", ok, flush=True)
    return ok


def main():
    t0 = time.perf_counter()
    dedup = load_dedup()
    rows = []
    ids_random(dedup, rows)
    print(f"IDS2018 random done {time.perf_counter() - t0:.1f}s", flush=True)
    t = time.perf_counter()
    cti_random(rows)
    print(f"CTI done {time.perf_counter() - t:.1f}s", flush=True)
    t = time.perf_counter()
    grouped(dedup, rows)
    print(f"grouped done {time.perf_counter() - t:.1f}s", flush=True)
    new = pd.DataFrame(rows)
    if not validate(new):
        sys.exit("validation failed, nothing written")
    new.to_csv(OUT, index=False)
    print(f"elapsed {time.perf_counter() - t0:.1f}s")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
