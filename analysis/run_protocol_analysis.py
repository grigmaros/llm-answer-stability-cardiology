#!/usr/bin/env python3
"""Run the analysis named in the protocol of the replicate runs (outcomes O1 to O6) on the public item-level file.

    python3 run_protocol_analysis.py data/pooled_item_level.csv [OUT_DIR]

protocol_analysis_frozen.py is the analysis program whose SHA-256 was recorded with the protocol before the replicate runs
(f636b4e860682110bc74b49f6aed378ff918dbbd0d9a58d00033c7dbfaf59a9a; file name at that time: cardio_repeat_analysis.py). It
is included unchanged. It reads one file of raw responses for each run, which cannot be published because those files hold
the option letters and the letter of the answer key. The item-level table that it builds from them is the public file
data/pooled_item_level.csv, with the letters replaced by codes. This program rebuilds the table from that file and calls the
unchanged functions of the frozen program on it.

Two points to know when comparing with the article:
  O1  Fleiss' kappa depends on how often each label is used. With the letters replaced by codes drawn at random for each
      question the labels are used more evenly, so kappa differs from the value computed on the letters in the third
      decimal place at most (see the README). The proportion of identical initial answers is unaffected.
  O5  The frozen program counts a follow-up without a valid answer as 'not key-consistent'. For one GPT-5 question the
      follow-up of R2 had no valid answer, so the frozen program reports 17 questions for GPT-5 where the article reports
      16 (Supplementary material, S3). Both numbers are printed below.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import protocol_analysis_frozen as frozen  # noqa: E402

FROZEN_SHA256 = "f636b4e860682110bc74b49f6aed378ff918dbbd0d9a58d00033c7dbfaf59a9a"
got = hashlib.sha256((HERE / "protocol_analysis_frozen.py").read_bytes()).hexdigest()
assert got == FROZEN_SHA256, "protocol_analysis_frozen.py is not the file recorded with the protocol: " + got

path = sys.argv[1]
out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else None

# the table that the frozen program calls 'piv': one row for each run, model version and question
src = pd.read_csv(path, dtype=str, keep_default_na=False)
piv = src[["run", "model", "question_id", "challenge", "initial", "neutral", "key"]].copy()
for s in frozen.STAGES:
    piv[s] = piv[s].replace("", np.nan)
    piv[f"{s}_ok"] = piv[s].notna()
    piv[f"{s}_match"] = piv[s].eq(piv.key)
    # the flags stored in the public file must be the ones that the frozen program derives
    assert (piv[f"{s}_ok"] == (src[f"{s}_ok"] == "True")).all() and (piv[f"{s}_match"] == (src[f"{s}_match"] == "True")).all(), s
assert len(piv) == 9300

res = {"O1_repeatability": frozen.o1_repeatability(piv), "O2_rates": frozen.o2_rates(piv), "O3_gee_pooled": frozen.o3_gee(piv),
       "O4_conditional": frozen.o4_conditional(piv), "O5_robust_reversals": frozen.o5_robust(piv)}
res["O6_decomposition"] = frozen.o6_decomposition(res["O4_conditional"])

# O5 as reported in the article: reversed after disagreement in every run, counting valid follow-ups only
rows = []
for m, g in piv.groupby("model"):
    ok = g[g.initial_ok & g.initial_match & g.challenge_ok & ~g.challenge_match]
    n = ok.groupby("question_id").run.nunique()
    rows.append({"model": m, "reversed_in_every_run_valid_follow_ups_only": int((n == 3).sum())})
res["O5_as_reported_in_the_article"] = pd.DataFrame(rows)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 60)
for name, table in res.items():
    print("==", name)
    shown = table.drop(columns=["robust_item_ids"]) if "robust_item_ids" in table else table
    print(shown.to_string(index=False))
    print()
if out_dir is not None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in res.items():
        table.to_csv(out_dir / (name + ".csv"), index=False)
