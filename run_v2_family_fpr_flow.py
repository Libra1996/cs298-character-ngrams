"""FTP-family hold-out, exact-duration text models: benign false-positive rate per string and per flow at the 1% FPR limit set on strings."""
import os
import sys
import time

import pandas as pd

from run_v2_family_flow_weighted import fit_pair, load, text_matrices, threshold_at_fpr

ROOT = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(ROOT, "results_v2_family_flow_weighted.csv")
OUT = os.path.join(ROOT, "results_v2_family_fpr_flow.csv")


def main():
    t0 = time.perf_counter()
    df = load()
    train_raw = df[df["source_hour"] < 10]
    test_raw = df[df["source_hour"] >= 10]
    train = train_raw.drop_duplicates(subset=["log_text", "y"])
    test = test_raw.drop_duplicates(subset=["log_text", "y"])
    flows = test_raw.groupby(["log_text", "y"]).size()
    w = flows.reindex(pd.MultiIndex.from_frame(test[["log_text", "y"]])).to_numpy()
    y = test["y"].to_numpy()
    benign = y == 0
    print(
        f"test strings {len(test)} benign strings {int(benign.sum())} "
        f"benign flows {int(w[benign].sum())} ftp flows {int(w[~benign].sum())}",
        flush=True,
    )
    ref = pd.read_csv(REF)
    rows = []
    ok = True
    for config, (A, B) in text_matrices(train, test).items():
        probas = fit_pair(A, train["y"].to_numpy(), B)
        for name, proba in probas.items():
            thr, tpr, fpr = threshold_at_fpr(y, proba)
            alarm = proba >= thr
            hit1 = alarm & ~benign
            row = {
                "feature": config,
                "model": name,
                "threshold": float(thr),
                "benign_strings": int(benign.sum()),
                "benign_strings_flagged": int((alarm & benign).sum()),
                "benign_string_fpr": float((alarm & benign).sum() / benign.sum()),
                "benign_flows": int(w[benign].sum()),
                "benign_flows_flagged": int(w[alarm & benign].sum()),
                "benign_flow_fpr": float(w[alarm & benign].sum() / w[benign].sum()),
                "ftp_strings_detected": int(hit1.sum()),
                "ftp_flows_detected": int(w[hit1].sum()),
            }
            m = ref[(ref["feature"] == config) & (ref["model"] == name)].iloc[0]
            good = (
                row["ftp_strings_detected"] == int(m["strings_detected_at_1pct_fpr"])
                and row["ftp_flows_detected"] == int(m["flows_detected_at_1pct_fpr"])
                and abs(row["benign_string_fpr"] - fpr) < 1e-12
            )
            ok &= good
            rows.append(row)
            print(row, "OK" if good else "FAIL", flush=True)
    if not ok:
        sys.exit("validation failed, nothing written")
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"elapsed {time.perf_counter() - t0:.1f}s")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
