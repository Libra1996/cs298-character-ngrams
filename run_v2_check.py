"""Re-run exact-duration Word LR and Char LR on the grouped split and compare with results_grouped_seeds.csv."""
import os
import time

import numpy as np
import pandas as pd

from run_grouped_seeds import SEEDS, grouped_split, load_dedup, score_text

ROOT = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(ROOT, "results_grouped_seeds.csv")
OUT = os.path.join(ROOT, "results_v2_check.csv")
TOL = 1e-6


def main():
    t0 = time.perf_counter()
    dedup = load_dedup()
    ref = pd.read_csv(REF)
    rows = []
    for seed in SEEDS:
        mask = grouped_split(dedup, seed)
        test = dedup.loc[mask]
        train = dedup.loc[~mask]
        ftp_in_test = bool((test["attack_name"] == "FTP-BruteForce").any())
        rows.append(score_text("Lexical-Word", "word", (1, 2), train, test, seed, ftp_in_test))
        rows.append(score_text("Structural-Char", "char", (3, 5), train, test, seed, ftp_in_test))
    new = pd.DataFrame(rows)
    merged = new.merge(ref, on=["seed", "feature", "model"], suffixes=("_new", "_ref"))
    cols = [c for c in ref.columns if c not in ("seed", "feature", "model")]
    out = merged[["seed", "feature", "model"]].copy()
    for c in cols:
        out[c + "_new"] = merged[c + "_new"]
        out[c + "_ref"] = merged[c + "_ref"]
    out["max_abs_diff"] = np.max(
        np.abs(np.column_stack([merged[c + "_new"].astype(float) - merged[c + "_ref"].astype(float) for c in cols])),
        axis=1,
    )
    out["match"] = out["max_abs_diff"] <= TOL
    out.to_csv(OUT, index=False)
    print(out[["seed", "feature", "f1_macro_new", "f1_macro_ref", "max_abs_diff", "match"]].to_string(index=False))
    print("rows compared", len(out), "of", len(new))
    print("all match", bool(out["match"].all()) and len(out) == len(new))
    print(f"elapsed {time.perf_counter() - t0:.1f}s")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
