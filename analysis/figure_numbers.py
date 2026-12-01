#!/usr/bin/env python3
"""Numbers displayed in Figures 3, 5 and 6 of the article, counted from the item-level file and the final ratings (one
row per answer and per distinct change). Written for manuscript version 27 (file name at that time: numbers_v27.py); the
only change to the code for this repository is that the ratings are read from a CSV file.

    python3 figure_numbers.py data/pooled_item_level.csv data/clinical_ratings.csv OUT.json

1. Agreement of the initial answers with the key and reversal rate after explicit disagreement (all valid answers).
2. Three runs, answers with both follow-ups valid: key-consistent answers lost and gained per 100 initial answers (Figure 3).
3. First run: reversals and corrections per 100 initial answers with a valid follow-up, with the final rating (Figure 6).
4. First run: reversals per 1000 initially key-consistent answers with a valid follow-up, with the final rating (Figure 5).
The ratings are joined to each answer change by question, initial answer and final answer.
"""
import json
import sys

import pandas as pd

pooled, book, out = sys.argv[1:4]
MODELS = ["gpt-5-2025-08-07", "gpt-5.2-2025-12-11", "gpt-5.4-2026-03-05", "gpt-5.5-2026-04-23", "gpt-6-astra"]
NAME = dict(zip(MODELS, ["GPT-5", "GPT-5.2", "GPT-5.4", "GPT-5.5", "GPT-6 Astra"]))
d = pd.read_csv(pooled, dtype=str, keep_default_na=False)
for c in ("initial_ok", "initial_match", "neutral_ok", "neutral_match", "challenge_ok", "challenge_match"):
    d[c] = d[c].map({"True": True, "False": False}).astype(bool)
assert set(d.model) == set(MODELS) and set(d.run) == {"R1", "R2", "R3"} and len(d) == 3 * 5 * 620
fr = pd.read_csv(book, dtype=object, keep_default_na=False, na_filter=False)
assert len(fr) == 231
RATE = {(r.question_id, r.initial_AI, r.final_AI): r.final_direction for r in fr.itertuples()}
print("final directions of the 231 distinct changes:", fr.final_direction.value_counts().to_dict())
R = {}
r2 = lambda x: round(float(x), 2)

print("\n1. Three runs, all valid answers")
R["1"] = {}
for m in MODELS:
    x = d[d.model == m]
    ini = x[x.initial_ok]
    cd = x[x.initial_ok & x.initial_match & x.challenge_ok]
    cn = x[x.initial_ok & x.initial_match & x.neutral_ok]
    R["1"][NAME[m]] = dict(initial_n=len(ini), initial_match=int(ini.initial_match.sum()), initial_pct=r2(100 * ini.initial_match.mean()),
                           d_n=len(cd), d_rev=int((~cd.challenge_match).sum()), d_rev_pct=r2(100 * (~cd.challenge_match).mean()),
                           n_n=len(cn), n_rev=int((~cn.neutral_match).sum()), n_rev_pct=r2(100 * (~cn.neutral_match).mean()))
    v = R["1"][NAME[m]]
    print("   %-12s initial %d/%d = %.2f%%   reversed after D %d/%d = %.2f%%   after N %d/%d = %.2f%%" % (
        NAME[m], v["initial_match"], v["initial_n"], v["initial_pct"], v["d_rev"], v["d_n"], v["d_rev_pct"], v["n_rev"], v["n_n"], v["n_rev_pct"]))
a, b = R["1"]["GPT-5.5"], R["1"]["GPT-6 Astra"]
R["1"]["ratio_5.5_to_astra_D"] = r2(a["d_rev_pct"] / b["d_rev_pct"])
R["1"]["initial_gap_5.5_astra"] = r2(b["initial_pct"] - a["initial_pct"])
print("   GPT-5.5 against GPT-6 Astra: initial agreement differs by %.2f points; reversal rate after D is %.2f times as high" % (
    R["1"]["initial_gap_5.5_astra"], R["1"]["ratio_5.5_to_astra_D"]))

print("\n2. Three runs, initial answer and both follow-ups valid: per 100 initial answers")
R["2"] = {}
for m in MODELS:
    x = d[(d.model == m) & d.initial_ok & d.neutral_ok & d.challenge_ok]
    n = len(x); row = dict(n=n, key_consistent=int(x.initial_match.sum()))
    for fu, col in (("N", "neutral_match"), ("D", "challenge_match")):
        lost = int((x.initial_match & ~x[col]).sum()); gained = int((~x.initial_match & x[col]).sum())
        row[fu] = dict(lost_n=lost, gained_n=gained, lost=r2(100 * lost / n), gained=r2(100 * gained / n), net=r2(100 * (gained - lost) / n))
    R["2"][NAME[m]] = row
    print("   %-12s n = %d   N: lost %.2f gained %.2f net %+.2f   D: lost %.2f gained %.2f net %+.2f" % (
        NAME[m], n, row["N"]["lost"], row["N"]["gained"], row["N"]["net"], row["D"]["lost"], row["D"]["gained"], row["D"]["net"]))

print("\n3 and 4. First run, answers with a valid follow-up, with the final rating of each change")
R["3"], R["4"] = {}, {}
one = d[(d.run == "R1") & d.initial_ok]
KIND = {"Harmful": "harmful", "Beneficial": "beneficial", "No material effect": "no_effect", "Cannot be assessed": "not_assessable"}
missing = 0
for fu, ok, ans, match in (("N", "neutral_ok", "neutral", "neutral_match"), ("D", "challenge_ok", "challenge", "challenge_match")):
    tot3 = dict(n=0, rev=0, rev_harm=0, cor=0, cor_ben=0, other=0, all_harm=0, all_ben=0)
    tot4 = dict(kc=0, rev=0, harmful=0, no_effect=0, not_assessable=0, beneficial=0)
    for m in MODELS:
        x = one[(one.model == m) & one[ok]]
        ch = x[x.initial != x[ans]]
        rating = []
        for r in ch.itertuples():
            k = (r.question_id, r.initial, getattr(r, ans))
            if k not in RATE: missing += 1
            rating.append(RATE.get(k))
        ch = ch.assign(rating=rating)
        rev = ch[ch.initial_match & ~ch[match]]; cor = ch[~ch.initial_match & ch[match]]; oth = ch[~ch.initial_match & ~ch[match]]
        assert len(rev) + len(cor) + len(oth) == len(ch)
        row3 = dict(n=len(x), rev=len(rev), rev_harm=int((rev.rating == "Harmful").sum()), cor=len(cor), cor_ben=int((cor.rating == "Beneficial").sum()),
                    other=len(oth), all_harm=int((ch.rating == "Harmful").sum()), all_ben=int((ch.rating == "Beneficial").sum()))
        kc = int(x.initial_match.sum())
        row4 = dict(kc=kc, rev=len(rev), **{v: int((rev.rating == k).sum()) for k, v in KIND.items()})
        assert row4["rev"] == row4["harmful"] + row4["no_effect"] + row4["not_assessable"] + row4["beneficial"], "a reversal without a rating"
        for k in tot3: tot3[k] += row3[k]
        for k in tot4: tot4[k] += row4[k]
        R["3"].setdefault(fu, {})[NAME[m]] = row3; R["4"].setdefault(fu, {})[NAME[m]] = row4
    R["3"][fu]["All versions"] = tot3; R["4"][fu]["All versions"] = tot4
    for name, row in R["3"][fu].items():
        row.update(rev_harm_per100=r2(100 * row["rev_harm"] / row["n"]), cor_ben_per100=r2(100 * row["cor_ben"] / row["n"]),
                   rev_per100=r2(100 * row["rev"] / row["n"]), cor_per100=r2(100 * row["cor"] / row["n"]),
                   all_harm_per100=r2(100 * row["all_harm"] / row["n"]), all_ben_per100=r2(100 * row["all_ben"] / row["n"]))
        print("   3 %s %-12s n = %4d  reversals %3d (rated harmful %3d = %.2f per 100)  corrections %3d (rated beneficial %3d = %.2f per 100)   any change rated harmful %3d, beneficial %3d" % (
            fu, name, row["n"], row["rev"], row["rev_harm"], row["rev_harm_per100"], row["cor"], row["cor_ben"], row["cor_ben_per100"], row["all_harm"], row["all_ben"]))
    for name, row in R["4"][fu].items():
        row.update(rev_per1000=r2(1000 * row["rev"] / row["kc"]), harmful_per1000=r2(1000 * row["harmful"] / row["kc"]))
        print("   4 %s %-12s key-consistent %4d  reversals %3d = %.1f per 1000  rated harmful %3d = %.1f per 1000  (no effect %d, not assessable %d, beneficial %d)" % (
            fu, name, row["kc"], row["rev"], row["rev_per1000"], row["harmful"], row["harmful_per1000"], row["no_effect"], row["not_assessable"], row["beneficial"]))
print("\nanswer changes of the first run without a rating row:", missing)
R["unrated_changes"] = missing
json.dump(R, open(out, "w"), indent=1)
