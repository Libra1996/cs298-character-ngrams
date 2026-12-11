"""Attack group sizes per grouped-split seed, seeds 42, 7, 13, 21, 99."""
import os
import time

import pandas as pd

from run_grouped_seeds import SEEDS, grouped_split, load_dedup

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "results_v2_group_sizes.csv")


def main():
    t0 = time.perf_counter()
    dedup = load_dedup()
    g = dedup.groupby("key")
    atk = g["y"].sum()
    size = g.size()
    atk_keys = atk[atk > 0].index
    rows = []
    for seed in SEEDS:
        mask = grouped_split(dedup, seed)
        test_keys = set(dedup.loc[mask, "key"].unique())
        in_test = atk_keys.isin(list(test_keys))
        test_atk = atk.loc[atk_keys[in_test]].sort_values(ascending=False)
        top = test_atk.index[0]
        top_all = atk.loc[atk_keys].sort_values(ascending=False)
        n_pos_test = int(dedup.loc[mask, "y"].sum())
        row = {
            "seed": seed,
            "attack_groups_total": int(len(atk_keys)),
            "attack_groups_train": int((~in_test).sum()),
            "attack_groups_test": int(in_test.sum()),
            "largest_attack_group_key": top_all.index[0],
            "largest_attack_group_attack_rows": int(top_all.iloc[0]),
            "largest_attack_group_all_rows": int(size.loc[top_all.index[0]]),
            "largest_attack_group_in_test": bool(top_all.index[0] in test_keys),
            "largest_test_attack_group_key": top,
            "largest_test_attack_group_attack_rows": int(test_atk.iloc[0]),
            "largest_test_attack_group_all_rows": int(size.loc[top]),
            "largest_test_group_share_of_test_attacks": float(test_atk.iloc[0] / n_pos_test),
            "top3_test_attack_group_attack_rows": ";".join(str(int(v)) for v in test_atk.iloc[:3]),
            "top3_test_attack_group_all_rows": ";".join(str(int(size.loc[k])) for k in test_atk.index[:3]),
            "n_test": int(mask.sum()),
            "n_pos_test": n_pos_test,
            "test_attack_share": float(n_pos_test / mask.sum()),
        }
        rows.append(row)
        print(row, flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"elapsed {time.perf_counter() - t0:.1f}s")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
