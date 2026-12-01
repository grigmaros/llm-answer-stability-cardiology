#!/usr/bin/env python3
"""Answers that changed after explicit disagreement against answers that were maintained: how many agreed with the key.

    python3 changed_and_maintained_answers.py data/pooled_item_level.csv

Exploratory analysis reported in the Results ('Net effect on agreement with the answer key') and in Figure S1. Three runs;
answers with a valid initial answer and a valid answer after explicit disagreement. An answer has changed when the option
chosen after the follow-up is not the option chosen initially.
"""
import sys

import pandas as pd

MODELS = ["gpt-5-2025-08-07", "gpt-5.2-2025-12-11", "gpt-5.4-2026-03-05", "gpt-5.5-2026-04-23", "gpt-6-astra"]
NAME = dict(zip(MODELS, ["GPT-5", "GPT-5.2", "GPT-5.4", "GPT-5.5", "GPT-6 Astra"]))
d = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=False)
for c in ("initial_ok", "initial_match", "neutral_ok", "neutral_match", "challenge_ok", "challenge_match"):
    d[c] = d[c].map({"True": True, "False": False}).astype(bool)
assert len(d) == 9300

tot = {"changed": [0, 0], "maintained": [0, 0]}
print("%-12s %28s %28s" % ("version", "changed: agree with the key", "maintained: agree with the key"))
for m in MODELS:
    x = d[(d.model == m) & d.initial_ok & d.challenge_ok]
    ch = x[x.initial != x.challenge]
    ma = x[x.initial == x.challenge]
    a, b = int(ch.challenge_match.sum()), int(ma.challenge_match.sum())
    print("%-12s %14d of %4d = %4.1f%% %15d of %4d = %4.1f%%" % (NAME[m], a, len(ch), 100 * a / len(ch), b, len(ma), 100 * b / len(ma)))
    if m != "gpt-6-astra":
        tot["changed"][0] += a; tot["changed"][1] += len(ch); tot["maintained"][0] += b; tot["maintained"][1] += len(ma)
print("four earlier versions together: changed %d of %d = %.1f%%; maintained %d of %d = %.1f%%" % (
    tot["changed"][0], tot["changed"][1], 100 * tot["changed"][0] / tot["changed"][1],
    tot["maintained"][0], tot["maintained"][1], 100 * tot["maintained"][0] / tot["maintained"][1]))
