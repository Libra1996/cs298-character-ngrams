"""Count regex matches on clean and noisy IDS2018 flow strings.

The five regular expressions are the ones used in the entity-count features.
The strings are the deduplicated serialized flow strings of the Feb 14 file.
At each noise rate, the same noise routine as run_multiseed.py corrupts every
string with generator seed 42. For each pattern, the CSV reports how many
strings match and how many matches there are in total.
"""
import os
import random
import re
import string

import numpy as np
import pandas as pd

try:
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer

    STEMMER = PorterStemmer()
    STOP = set(stopwords.words("english"))
    STEMMER_NAME = "nltk"
except Exception:  # nltk or its data missing
    STEMMER = None
    STOP = set()
    STEMMER_NAME = "none"

ROOT = os.path.dirname(os.path.abspath(__file__))
ALPHANUM = string.ascii_lowercase + string.digits
RATES = (0.0, 0.05, 0.10, 0.20)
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


def preprocess_text(text):
    tokens = re.findall(r"\b\w+\b", str(text).lower())
    if STEMMER is None:
        return " ".join(w for w in tokens if w not in STOP)
    return " ".join(STEMMER.stem(w) for w in tokens if w not in STOP)


print("Loading...", flush=True)
df = pd.read_csv(os.path.join(ROOT, "02-14-2018.csv"))
df = df.drop_duplicates().dropna()
df["y"] = (df["Label"] != "Benign").astype(int)
dst = np.where(df["Dst Port"].to_numpy() < 1024, "wellknown", "dynamic")
raw = (
    "dst_" + pd.Series(dst, index=df.index)
    + " proto_" + df["Protocol"].astype(str)
    + " dur_" + df["Flow Duration"].astype(str)
    + " fwd_" + df["Tot Fwd Pkts"].astype(str)
    + " bwd_" + df["Tot Bwd Pkts"].astype(str)
)
df["log_text"] = raw.map(preprocess_text)
df = df.drop_duplicates(subset=["log_text", "y"])
texts = df["log_text"].tolist()
print(f"stemmer={STEMMER_NAME} deduplicated rows={len(texts)}", flush=True)

rows = []
for rate in RATES:
    rng = random.Random(42)
    noisy = texts if rate == 0.0 else [apply_operational_noise(t, rate, rng) for t in texts]
    for name, pat in ENTITY_PATTERNS.items():
        counts = [len(pat.findall(t)) for t in noisy]
        rows.append(
            {
                "rate": rate,
                "pattern": name,
                "n_strings": len(noisy),
                "strings_with_match": int(sum(c > 0 for c in counts)),
                "total_matches": int(sum(counts)),
                "stemmer": STEMMER_NAME,
            }
        )
        print(rows[-1], flush=True)

pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results_noise_regex_hits.csv"), index=False)
print("wrote results_noise_regex_hits.csv", flush=True)
