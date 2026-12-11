"""All timed setups in one session at batch 32, interleaved rounds, forests on one core."""
import os
import platform
import re
import time
from io import BytesIO

import joblib
import numpy as np
import pandas as pd
import psutil
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "results_v2_timing.csv")
RAW = os.path.join(ROOT, "results_v2_timing_raw.csv")
BATCH = 32
N_WARMUP = 5
N_ROUNDS = 300
SEED = 42
DROP = {"Timestamp", "Label", "y", "log_text", "key", "attack_name"}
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
THESIS = {
    ("inference", "Lexical-Word", "Ensemble"): (7.23, 10.80),
    ("inference", "Structural-Char", "Logistic Regression"): (0.159, 0.26),
    ("inference", "Structural-Char", "Ensemble"): (8.38,),
    ("inference", "Hybrid-Robust", "Ensemble"): (8.34,),
    ("inference", "Char-Hashing", "Logistic Regression"): (0.157,),
    ("inference", "Numeric-78", "Random Forest"): (9.13,),
    ("end_to_end", "Numeric-78", "Random Forest"): (11.51,),
    ("end_to_end", "Lexical-Word", "Ensemble"): (20.20,),
    ("end_to_end", "Structural-Char", "Logistic Regression"): (5.64,),
}


def preprocess_text(text, stemmer, stop):
    tokens = re.findall(r"\b\w+\b", str(text).lower())
    return " ".join(stemmer.stem(w) for w in tokens if w not in stop)


def make_models():
    return {
        "Logistic Regression": LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=10, n_jobs=-1, random_state=42
        ),
        "Ensemble": VotingClassifier(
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


def force_one_core(model):
    if hasattr(model, "named_estimators_"):
        model.named_estimators_["rf"].n_jobs = 1
        for name, est in model.estimators:
            if name == "rf":
                est.n_jobs = 1
        for est in model.estimators_:
            if isinstance(est, RandomForestClassifier):
                est.n_jobs = 1
    elif isinstance(model, RandomForestClassifier):
        model.n_jobs = 1


def size_mb(obj):
    buf = BytesIO()
    joblib.dump(obj, buf, compress=3)
    return buf.tell() / (1024 * 1024)


def entity_frame(texts):
    return pd.DataFrame(
        [{name: len(pat.findall(t)) for name, pat in ENTITY_PATTERNS.items()} for t in texts]
    )[FEATURE_COLS].astype(float)


def snapshot(tag):
    procs = []
    for p in psutil.process_iter(["name"]):
        try:
            p.cpu_percent(None)
            procs.append(p)
        except psutil.Error:
            pass
    time.sleep(2.0)
    usage = []
    for p in procs:
        try:
            usage.append((p.cpu_percent(None), p.info["name"], p.memory_info().rss / 2**20))
        except psutil.Error:
            pass
    usage.sort(reverse=True)
    batt = psutil.sensors_battery()
    print(f"[{tag}] cpu_total {psutil.cpu_percent(interval=1.0):.1f}% "
          f"plugged {batt.power_plugged if batt else None} battery {batt.percent if batt else None}", flush=True)
    for cpu, name, rss in usage[:10]:
        print(f"[{tag}] {name} cpu {cpu:.1f}% rss {rss:.0f} MB", flush=True)


def summarize(arr):
    arr = np.asarray(arr, dtype=float)
    return {
        "n": int(len(arr)),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(arr.mean()),
        "sd_ms": float(arr.std(ddof=1)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
    }


def main():
    t_start = time.perf_counter()
    print(platform.platform(), platform.processor(), flush=True)
    snapshot("start")
    df = pd.read_pickle(os.path.join(ROOT, "cache_dedup_grouped.pkl"))
    y = df["y"].to_numpy()
    idx = np.arange(len(df))
    tr_i, te_i = train_test_split(idx, test_size=0.3, stratify=y, random_state=42)
    ytr, yte = y[tr_i], y[te_i]
    stemmer = PorterStemmer()
    stop = set(stopwords.words("english"))
    text_tr = df["log_text"].iloc[tr_i].tolist()
    text_te = df["log_text"].iloc[te_i].tolist()

    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=10000)
    char = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=10000)
    hasher = HashingVectorizer(analyzer="char", ngram_range=(3, 5), n_features=10000, alternate_sign=False)
    ent_scaler = StandardScaler(with_mean=True)
    Xtr_w, Xte_w = word.fit_transform(text_tr), word.transform(text_te)
    Xtr_c, Xte_c = char.fit_transform(text_tr), char.transform(text_te)
    Xtr_hash, Xte_hash = hasher.transform(text_tr), hasher.transform(text_te)
    Xtr_e = csr_matrix(ent_scaler.fit_transform(entity_frame(text_tr)))
    Xte_e = csr_matrix(ent_scaler.transform(entity_frame(text_te)))
    Xtr_h, Xte_h = hstack([Xtr_c, Xtr_e]).tocsr(), hstack([Xte_c, Xte_e]).tocsr()

    cols = [c for c in df.columns if c not in DROP]
    num = df[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    imp = SimpleImputer(strategy="median")
    num_scaler = StandardScaler()
    Xtr_n = num_scaler.fit_transform(imp.fit_transform(num.iloc[tr_i]))
    Xte_n = num_scaler.transform(imp.transform(num.iloc[te_i]))
    raw_num = num.iloc[te_i].iloc[:BATCH]

    te = df.iloc[te_i].iloc[:BATCH]
    ports = te["Dst Port"].to_numpy()
    protos = te["Protocol"].to_numpy()
    durs = te["Flow Duration"].to_numpy()
    fwds = te["Tot Fwd Pkts"].to_numpy()
    bwds = te["Tot Bwd Pkts"].to_numpy()

    def texts_for():
        out = []
        for i in range(BATCH):
            dst = "wellknown" if ports[i] < 1024 else "dynamic"
            raw = f"dst_{dst} proto_{protos[i]} dur_{durs[i]} fwd_{fwds[i]} bwd_{bwds[i]}"
            out.append(preprocess_text(raw, stemmer, stop))
        return out

    batch_text = texts_for()
    if batch_text != text_te[:BATCH]:
        raise SystemExit("rebuilt batch strings differ from the cached test strings")

    featurizers = {
        "Lexical-Word": lambda t: word.transform(t),
        "Structural-Char": lambda t: char.transform(t),
        "Char-Hashing": lambda t: hasher.transform(t),
        "Semantic-Entity": lambda t: csr_matrix(ent_scaler.transform(entity_frame(t))),
        "Hybrid-Robust": lambda t: hstack([char.transform(t), csr_matrix(ent_scaler.transform(entity_frame(t)))]).tocsr(),
    }
    pieces = {
        "Lexical-Word": (Xtr_w, Xte_w, {"featurizer": word}),
        "Structural-Char": (Xtr_c, Xte_c, {"featurizer": char}),
        "Semantic-Entity": (Xtr_e, Xte_e, {"entity_scaler": ent_scaler}),
        "Hybrid-Robust": (Xtr_h, Xte_h, {"featurizer": char, "entity_scaler": ent_scaler}),
        "Char-Hashing": (Xtr_hash, Xte_hash, {"featurizer": hasher}),
    }
    setups = []
    for feature, (A, B, extra) in pieces.items():
        models = make_models()
        if feature == "Char-Hashing":
            models = {"Logistic Regression": models["Logistic Regression"]}
        for name, model in models.items():
            t = time.perf_counter()
            model.fit(A, ytr)
            force_one_core(model)
            f1 = float(f1_score(yte, model.predict(B), average="macro", zero_division=0))
            sz = size_mb({"model": model, **extra})
            setups.append((feature, name, model, B[:BATCH], f1, sz))
            print(f"fit {feature} {name} F1 {f1:.4f} size {sz:.4f} MB {time.perf_counter() - t:.1f}s", flush=True)
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1, random_state=42)
    rf.fit(Xtr_n, ytr)
    force_one_core(rf)
    f1 = float(f1_score(yte, rf.predict(Xte_n), average="macro", zero_division=0))
    sz = size_mb((imp, num_scaler, rf))
    print(f"fit Numeric-78 Random Forest F1 {f1:.4f} size {sz:.4f} MB", flush=True)

    tasks = [("prep", "Text", "serialize+stem", texts_for)]
    for feature, fn in featurizers.items():
        tasks.append(("featurize", feature, "-", lambda fn=fn: fn(batch_text)))
    tasks.append(("featurize", "Numeric-78", "-", lambda: num_scaler.transform(imp.transform(raw_num))))
    meta = {}
    for feature, name, model, xb, f1m, szm in setups:
        fz = featurizers[feature]
        tasks.append(("inference", feature, name, lambda m=model, x=xb: m.predict_proba(x)))
        tasks.append(("end_to_end", feature, name, lambda m=model, fz=fz: m.predict_proba(fz(texts_for()))))
        meta[(feature, name)] = (f1m, szm)
    Xte_n_b = Xte_n[:BATCH]
    tasks.append(("inference", "Numeric-78", "Random Forest", lambda: rf.predict_proba(Xte_n_b)))
    tasks.append((
        "end_to_end", "Numeric-78", "Random Forest",
        lambda: rf.predict_proba(num_scaler.transform(imp.transform(raw_num))),
    ))
    meta[("Numeric-78", "Random Forest")] = (f1, sz)
    print(f"tasks {len(tasks)} warmup {N_WARMUP} rounds {N_ROUNDS} setup {time.perf_counter() - t_start:.1f}s", flush=True)

    rng = np.random.RandomState(SEED)
    for _ in range(N_WARMUP):
        for k in rng.permutation(len(tasks)):
            tasks[k][3]()
    raw_rows = []
    t_loop = time.perf_counter()
    for r in range(N_ROUNDS):
        for pos, k in enumerate(rng.permutation(len(tasks))):
            stage, feature, model, fn = tasks[k]
            t0 = time.perf_counter()
            fn()
            ms = (time.perf_counter() - t0) * 1000.0
            raw_rows.append({"round": r, "position": pos, "stage": stage, "feature": feature, "model": model, "ms": ms})
        if (r + 1) % 50 == 0:
            print(f"round {r + 1} {time.perf_counter() - t_loop:.1f}s", flush=True)
    raw = pd.DataFrame(raw_rows)
    raw.to_csv(RAW, index=False)

    rows = []
    for (stage, feature, model), g in raw.groupby(["stage", "feature", "model"], sort=False):
        row = {"stage": stage, "feature": feature, "model": model, "batch": BATCH}
        row.update(summarize(g["ms"]))
        row["flows_per_s_median"] = BATCH / row["median_ms"] * 1000.0
        f1m, szm = meta.get((feature, model), (np.nan, np.nan))
        row["f1_macro"] = f1m
        row["size_mb"] = szm
        ref = THESIS.get((stage, feature, model))
        row["thesis_median_ms"] = ";".join(str(v) for v in ref) if ref else ""
        row["flag_over_30pct"] = bool(ref) and min(abs(row["median_ms"] - v) / v for v in ref) > 0.30
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(out.round(4).to_string(index=False), flush=True)
    snapshot("end")
    print(f"timing loop {time.perf_counter() - t_loop:.1f}s total {time.perf_counter() - t_start:.1f}s", flush=True)
    print("wrote", OUT, RAW, flush=True)


if __name__ == "__main__":
    main()
