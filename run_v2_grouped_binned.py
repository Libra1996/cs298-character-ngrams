"""Binned-duration Word and Char TF-IDF + LR on the grouped split, seeds 42, 7, 13, 21, 99."""
import os
import time

import pandas as pd

from run_grouped_seeds import SEEDS, grouped_split, load_dedup, score_text

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "results_v2_grouped_binned.csv")


def duration_bin(d):
    if d <= 0:
        return "dur_0"
    if d < 1_000:
        return "dur_lt1ms"
    if d < 100_000:
        return "dur_lt100ms"
    if d < 1_000_000:
        return "dur_lt1s"
    if d < 10_000_000:
        return "dur_lt10s"
    if d < 60_000_000:
        return "dur_lt60s"
    return "dur_ge60s"


def binned_frame(dedup):
    dur = dedup["Flow Duration"].astype("int64")
    text = dedup["log_text"].str.replace(r"dur_\d+", "DURBIN", regex=True)
    text = [t.replace("DURBIN", duration_bin(d)) for t, d in zip(text, dur)]
    out = dedup[["key", "y", "attack_name"]].copy()
    out["log_text"] = text
    return out


def main():
    t0 = time.perf_counter()
    dedup = load_dedup()
    binned = binned_frame(dedup)
    unmatched = ~dedup["log_text"].str.contains(r"dur_\d+", regex=True)
    print("rows", len(binned), "rows without dur_<digits> token", int(unmatched.sum()), flush=True)
    print(binned["log_text"].str.extract(r"(dur_\w+)")[0].value_counts().to_string(), flush=True)
    rows = []
    for seed in SEEDS:
        ts = time.perf_counter()
        mask = grouped_split(dedup, seed)
        test = binned.loc[mask]
        train = binned.loc[~mask]
        ftp_in_test = bool((test["attack_name"] == "FTP-BruteForce").any())
        print(
            f"seed {seed} train {len(train)} test {len(test)} "
            f"atk {int(test['y'].sum())} share {test['y'].mean():.4f} "
            f"ftp_in_test {ftp_in_test} unmatched_in_test {int(unmatched[mask].sum())}",
            flush=True,
        )
        rows.append(score_text("Lexical-Word-Binned", "word", (1, 2), train, test, seed, ftp_in_test))
        rows.append(score_text("Structural-Char-Binned", "char", (3, 5), train, test, seed, ftp_in_test))
        pd.DataFrame(rows).to_csv(OUT, index=False)
        print(f"seed {seed} done in {time.perf_counter() - ts:.1f}s", flush=True)
    print(f"elapsed {time.perf_counter() - t0:.1f}s")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
