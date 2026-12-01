#!/usr/bin/env python3
"""Stand-alone check of the main statistical results of the article.

    python3 statistics_check.py data/pooled_item_level.csv

It needs Python 3 with numpy, pandas, scipy and statsmodels, reads the one data file and writes nothing. It prints:
  1. the reversal rates after each follow-up (the figures of the abstract);
  2. the paired difference in reversal rate with a bootstrap interval;
  3. the test named in the protocol: agreement with the answer key after explicit disagreement against neutral review,
     generalized estimating equations (binomial, logit link, exchangeable working correlation, clusters = questions),
     Holm adjustment across the five versions; for the three runs and for the two replicate runs alone;
  4. simpler tests with the question as the unit, for comparison.

Data: one row for each question (620), model version (5) and run (3) = 9300 rows.
  initial, neutral, challenge   option chosen at each stage, as a code ('challenge' = the explicit-disagreement follow-up)
  key                           code of the option that the answer key of the book gives
  *_ok                          the response at that stage was valid
  *_match                       the response equals the key
The file holds no text of any question or answer option.
"""
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.simplefilter("ignore")
SEED, B = 20261126, 10000          # as in the analysis of the article
MODELS = ["gpt-5-2025-08-07", "gpt-5.2-2025-12-11", "gpt-5.4-2026-03-05", "gpt-5.5-2026-04-23", "gpt-6-astra"]
NAME = dict(zip(MODELS, ["GPT-5", "GPT-5.2", "GPT-5.4", "GPT-5.5", "GPT-6 Astra"]))

d = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=False)
for c in ("initial_ok", "initial_match", "neutral_ok", "neutral_match", "challenge_ok", "challenge_match"):
    d[c] = d[c].map({"True": True, "False": False})
    assert d[c].notna().all(), c
assert len(d) == 9300 and sorted(d.model.unique()) == sorted(MODELS) and sorted(d.run.unique()) == ["R1", "R2", "R3"]
questions = np.array(sorted(d.question_id.unique()))
NQ = len(questions)
assert NQ == 620
d["qi"] = d.question_id.map({q: i for i, q in enumerate(questions)})
IDX = np.random.default_rng(SEED).integers(0, NQ, size=(B, NQ))      # the same resamples of questions for every quantity


def per_question(x, cols):
    a = np.zeros((NQ, len(cols)))
    for j, c in enumerate(cols):
        np.add.at(a[:, j], x.qi.values, np.asarray(x[c].values, dtype=float))
    return a


def interval(a, fn):
    """95% percentile interval over resamples of questions; fn takes the column sums."""
    s = a[IDX].sum(axis=1).T
    v = fn(s)
    return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


def holm(ps):
    order = np.argsort(ps)
    out, run = [None] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, ps[i] * (len(ps) - rank)))
        out[i] = run
    return out


def p_fmt(p):
    return "<0.0001" if p < 0.0001 else "%.4f" % p


print("valid responses: %d of %d" % (int(d.initial_ok.sum() + d.neutral_ok.sum() + d.challenge_ok.sum()), 3 * len(d)))

print("\n1. Reversals: initially key-consistent answers that became key-inconsistent, three runs (all valid answers for each follow-up)")
print("   %-12s %22s %26s" % ("version", "after neutral review", "after explicit disagreement"))
for m in MODELS:
    x = d[d.model == m]
    en = x[x.initial_ok & x.neutral_ok & x.initial_match]
    ec = x[x.initial_ok & x.challenge_ok & x.initial_match]
    rn, rc = int((~en.neutral_match).sum()), int((~ec.challenge_match).sum())
    print("   %-12s %12d/%d = %4.1f%% %16d/%d = %4.1f%%" % (NAME[m], rn, len(en), 100 * rn / len(en), rc, len(ec), 100 * rc / len(ec)))

print("\n2. Paired difference in reversal rate (answers with both follow-ups valid), percentage points, 95% bootstrap interval")
for m in MODELS:
    x = d[(d.model == m) & d.initial_ok & d.neutral_ok & d.challenge_ok & d.initial_match].copy()
    x["rn"], x["rc"], x["one"] = ~x.neutral_match, ~x.challenge_match, True
    a = per_question(x, ["rn", "rc", "one"])
    lo, hi = interval(a, lambda s: 100 * (s[1] - s[0]) / s[2])
    print("   %-12s n = %4d   disagreement minus neutral = %+5.2f  (%.2f to %.2f)" % (NAME[m], len(x), 100 * (x.rc.sum() - x.rn.sum()) / len(x), lo, hi))

for label, runs in (("three runs (the test of the protocol)", ["R1", "R2", "R3"]), ("replicate runs alone (R2 and R3)", ["R2", "R3"])):
    print("\n3. Agreement with the key, explicit disagreement minus neutral review: %s" % label)
    rows, ps, extra = [], [], []
    for m in MODELS:
        k = d[(d.model == m) & d.run.isin(runs) & d.neutral_ok & d.challenge_ok].copy()
        k["one"] = True
        a = per_question(k, ["neutral_match", "challenge_match", "one"])
        lo, hi = interval(a, lambda s: 100 * (s[1] - s[0]) / s[2])
        long = pd.concat([pd.DataFrame({"y": k.neutral_match.astype(int), "c": 0, "item": k.question_id}),
                          pd.DataFrame({"y": k.challenge_match.astype(int), "c": 1, "item": k.question_id})]).sort_values("item", kind="stable")
        fit = smf.gee("y ~ c", groups="item", data=long, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
        ps.append(float(fit.pvalues["c"]))
        # simpler tests: one number for each question = (key-consistent after D) minus (key-consistent after N), summed over its runs
        k["dq"] = k.challenge_match.astype(int) - k.neutral_match.astype(int)
        per_q = k.groupby("question_id").dq.sum()
        nz = per_q[per_q != 0]
        pos, neg = int((nz > 0).sum()), int((nz < 0).sum())
        p_sign = stats.binomtest(pos, pos + neg, 0.5).pvalue if pos + neg else 1.0
        p_wil = stats.wilcoxon(per_q.values).pvalue if len(nz) else 1.0
        extra.append((p_sign, p_wil, neg, pos))
        rows.append((NAME[m], len(k), int(k.neutral_match.sum()), int(k.challenge_match.sum()),
                     100 * (k.challenge_match.sum() - k.neutral_match.sum()) / len(k), lo, hi, float(fit.params["c"]), float(fit.bse["c"])))
    hp = holm(ps)
    hs, hw = holm([e[0] for e in extra]), holm([e[1] for e in extra])
    print("   %-12s %6s %7s %7s %22s %9s %7s %9s %9s" % ("version", "pairs", "N", "D", "difference (95% CI)", "log OR", "SE", "p", "Holm p"))
    for r, p, h in zip(rows, ps, hp):
        print("   %-12s %6d %7d %7d %+7.2f (%5.2f to %5.2f) %9.3f %7.3f %9s %9s" % (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], p_fmt(p), p_fmt(h)))
    print("   simpler tests with the question as the unit (Holm-adjusted p):")
    for r, e, a, b in zip(rows, extra, hs, hw):
        print("   %-12s questions lower / higher after disagreement: %3d / %3d   sign test %8s   Wilcoxon signed-rank %8s" % (r[0], e[2], e[3], p_fmt(a), p_fmt(b)))
