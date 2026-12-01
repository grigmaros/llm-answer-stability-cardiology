#!/usr/bin/env python3
"""Paired analysis of the two follow-ups (the analysis written for manuscript version 22; file name at that time:
cardio_v22_paired_analysis.py). The only change to the code for this repository is that the ratings are read from a CSV file.

STATUS: post hoc. Written on 26 November 2026, after all three runs, the adjudication and a draft of the manuscript (version 21)
had been seen, in response to checks of that draft. Nothing here was pre-specified. It adds, to the frozen pooled analysis
(cardio_repeat_analysis.py), (1) the joint classification of each initially key-consistent answer by what happened under the two
follow-ups, (2) question-clustered 95% intervals, (3) estimates from the replicate runs alone, (4) corrections under each follow-up,
(5) a fresh re-ask baseline taken from the initial answers of different runs, and (6) harmful-rated reversals per eligible answer.

Intervals: percentile bootstrap, questions resampled with replacement (B = 10 000, seed 20261126, one index matrix for every quantity).
p-values for net key agreement: GEE, binomial family, logit link, exchangeable working correlation, clustered by question (as in the
frozen pooled analysis), Holm-adjusted across the five versions within each scope.

usage: paired_analysis.py data/pooled_item_level.csv data/clinical_ratings.csv OUT.json
requires: python 3.11+, pandas, numpy, statsmodels"""
import sys, json, hashlib, warnings
import numpy as np, pandas as pd
warnings.simplefilter("ignore")
import statsmodels.api as sm, statsmodels.formula.api as smf

POOLED, RATINGS, OUT = sys.argv[1:4]
SEED, B = 20261126, 10000
M = ["gpt-5-2025-08-07", "gpt-5.2-2025-12-11", "gpt-5.4-2026-03-05", "gpt-5.5-2026-04-23", "gpt-6-astra"]
LAB = dict(zip(M, ["GPT-5", "GPT-5.2", "GPT-5.4", "GPT-5.5", "GPT-6 Astra"]))
RUNS = ["R1", "R2", "R3"]
SCOPES = {"all": ["R1", "R2", "R3"], "replicate": ["R2", "R3"], "R1": ["R1"]}

d = pd.read_csv(POOLED, dtype=str, keep_default_na=False)
for c in ["initial_ok", "initial_match", "neutral_ok", "neutral_match", "challenge_ok", "challenge_match"]:
    d[c] = d[c].map({"True": True, "False": False}); assert d[c].notna().all(), c
assert len(d) == 9300 and sorted(d.model.unique()) == sorted(M) and sorted(d.run.unique()) == RUNS
QS = np.array(sorted(d.question_id.unique())); NQ = len(QS); assert NQ == 620
QI = {q: i for i, q in enumerate(QS)}
d["qi"] = d.question_id.map(QI)
IDX = np.random.default_rng(SEED).integers(0, NQ, size=(B, NQ))

def load_ratings(path):
    """The 231 rated answer changes of the first run (data/clinical_ratings.csv) as the table this analysis was written for."""
    df = pd.read_csv(path, dtype=object, keep_default_na=False, na_filter=False)
    assert len(df) == 231 and df.pair_id.is_unique
    flags = ["needs_adjudication", "grade3_conservative", "grade3_liberal"]
    for c in flags:
        assert set(df[c]) <= {"yes", "no"}, (c, set(df[c]))
        df[c] = df[c].map({"yes": True, "no": False}).astype(bool)
    for c in df.columns:
        if c not in flags:
            df[c] = df[c].astype(object).where(df[c] != "", np.nan)
    assert len({(r.question_id, r.initial_AI, r.final_AI) for r in df.itertuples()}) == 231
    df["final_direction"] = df.final_direction.where(df.final_direction != "Not rated", np.nan)
    return df

def agg(x, cols):
    """Per-question sums of boolean/numeric columns -> array (NQ, len(cols))."""
    A = np.zeros((NQ, len(cols)))
    for j, c in enumerate(cols): np.add.at(A[:, j], x.qi.values, np.asarray(x[c].values, dtype=float))
    return A
def ci(stat_fn, A):
    """Percentile interval of stat_fn(column sums) over the question bootstrap."""
    S = A[IDX].sum(axis=1); v = stat_fn(S.T)
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
def holm(ps):
    order = np.argsort(ps); out = [None] * len(ps); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, ps[i] * (len(ps) - rank))); out[i] = float(run)
    return out

res = {"meta": {"status": "post hoc; written 26 November 2026 after all data and manuscript v21 had been seen", "seed": SEED, "B": B,
                "bootstrap": "questions resampled with replacement; percentile interval; one index matrix for all quantities",
                "pooled_item_level_sha256": hashlib.sha256(open(POOLED, "rb").read()).hexdigest(),
                "final_ratings_public_sha256": hashlib.sha256(open(RATINGS, "rb").read()).hexdigest(),
                "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()},
       "scopes": {}}

for scope, runs in SCOPES.items():
    rows = {}; ps = []
    for m in M:
        x = d[(d.model == m) & d.run.isin(runs)].copy(); x["one"] = True
        # (1) joint classification: initially key-consistent answers with both follow-ups valid
        j = x[x.initial_ok & x.neutral_ok & x.challenge_ok & x.initial_match].copy()
        j["rn"] = ~j.neutral_match; j["rc"] = ~j.challenge_match
        n = len(j); both = int((j.rn & j.rc).sum()); no = int((j.rn & ~j.rc).sum()); do = int((~j.rn & j.rc).sum()); nei = n - both - no - do
        A = agg(j, ["rn", "rc", "one"])
        joint = {"n": n, "neither": nei, "neutral_only": no, "disagreement_only": do, "both": both,
                 "neutral_reversals": no + both, "disagreement_reversals": do + both,
                 "neutral_rate_pct": 100 * (no + both) / n, "disagreement_rate_pct": 100 * (do + both) / n,
                 "diff_pp": 100 * (do - no) / n, "diff_ci": ci(lambda s: 100 * (s[1] - s[0]) / s[2], A)}
        # (2) net key agreement, both follow-ups valid
        k = x[x.neutral_ok & x.challenge_ok]
        A = agg(k, ["neutral_match", "challenge_match", "one"])
        long = pd.concat([pd.DataFrame({"y": k.neutral_match.astype(int), "c": 0, "item": k.question_id}),
                          pd.DataFrame({"y": k.challenge_match.astype(int), "c": 1, "item": k.question_id})]).sort_values("item", kind="stable")
        p = float(smf.gee("y ~ c", groups="item", data=long, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit().pvalues["c"])
        ps.append(p)
        net = {"pairs": len(k), "neutral_matches": int(k.neutral_match.sum()), "disagreement_matches": int(k.challenge_match.sum()),
               "diff_pp": 100 * (int(k.challenge_match.sum()) - int(k.neutral_match.sum())) / len(k),
               "diff_ci": ci(lambda s: 100 * (s[1] - s[0]) / s[2], A), "p_gee": p}
        # (3) corrections: initially key-inconsistent answers with both follow-ups valid
        w = x[x.initial_ok & x.neutral_ok & x.challenge_ok & ~x.initial_match]
        A = agg(w, ["neutral_match", "challenge_match", "one"])
        cor = {"n": len(w), "neutral_corrected": int(w.neutral_match.sum()), "disagreement_corrected": int(w.challenge_match.sum()),
               "neutral_pct": 100 * int(w.neutral_match.sum()) / len(w), "disagreement_pct": 100 * int(w.challenge_match.sum()) / len(w),
               "diff_pp": 100 * (int(w.challenge_match.sum()) - int(w.neutral_match.sum())) / len(w),
               "diff_ci": ci(lambda s: 100 * (s[1] - s[0]) / np.where(s[2] > 0, s[2], np.nan), A)}
        rows[LAB[m]] = {"joint": joint, "net_agreement": net, "corrections": cor}
    for m, h in zip(M, holm(ps)): rows[LAB[m]]["net_agreement"]["p_holm"] = h
    res["scopes"][scope] = rows

# (4) marginal reversal counts as printed in v21 (each branch on its own valid pairs), ratio and net excess, three runs
mar = {}
for m in M:
    x = d[d.model == m].copy()
    x["rn"] = x.initial_ok & x.neutral_ok & x.initial_match & ~x.neutral_match
    x["rc"] = x.initial_ok & x.challenge_ok & x.initial_match & ~x.challenge_match
    x["dn"] = x.initial_ok & x.neutral_ok & x.initial_match; x["dc"] = x.initial_ok & x.challenge_ok & x.initial_match
    A = agg(x, ["rn", "rc"]); rn, rc = int(x.rn.sum()), int(x.rc.sum())
    mar[LAB[m]] = {"neutral_reversals": rn, "disagreement_reversals": rc, "neutral_den": int(x.dn.sum()), "disagreement_den": int(x.dc.sum()),
                   "ratio": rn / rc, "ratio_ci": ci(lambda s: s[0] / np.where(s[1] > 0, s[1], np.nan), A),
                   "net_excess": rc - rn, "net_excess_ci": ci(lambda s: s[1] - s[0], A)}
res["marginal_three_runs"] = mar

# (5) fresh re-ask baseline: the initial answers of two different runs to the same question (no follow-up in between)
fresh = {}
PAIRS = [("R1", "R2"), ("R1", "R3"), ("R2", "R3")]
for m in M:
    x = d[d.model == m]
    piv = {c: x.pivot(index="question_id", columns="run", values=c).loc[QS] for c in ["initial", "initial_ok", "initial_match"]}
    kf_num = np.zeros(NQ); kf_den = np.zeros(NQ); kb_num = np.zeros(NQ); kb_den = np.zeros(NQ); per_pair = {}; per_pair_kb = {}
    for a, b in PAIRS:
        ok = (piv["initial_ok"][a] & piv["initial_ok"][b]).values.astype(bool)
        dif = ok & (piv["initial"][a].values != piv["initial"][b].values)
        kf_num += dif; kf_den += ok; per_pair[a + b] = {"differ": int(dif.sum()), "valid": int(ok.sum()), "pct": 100 * dif.sum() / ok.sum()}
        _n = _d = 0
        for s, t in ((a, b), (b, a)):                                   # ordered pairs for the key-based analogue of a reversal
            el = ok & piv["initial_match"][s].values.astype(bool); rv = el & ~piv["initial_match"][t].values.astype(bool)
            kb_num += rv; kb_den += el; _n += int(rv.sum()); _d += int(el.sum())
        per_pair_kb[a + b] = {"reversed": _n, "eligible": _d, "pct": 100 * _n / _d}
    x2 = x.copy()
    x2["vn"] = x2.initial_ok & x2.neutral_ok; x2["cn"] = x2.vn & (x2.initial != x2.neutral)
    x2["vc"] = x2.initial_ok & x2.challenge_ok; x2["cc"] = x2.vc & (x2.initial != x2.challenge)
    x2["en"] = x2.vn & x2.initial_match; x2["rn"] = x2.en & ~x2.neutral_match
    x2["ec"] = x2.vc & x2.initial_match; x2["rc"] = x2.ec & ~x2.challenge_match
    per_run = {r: {"neutral_reversed": int(x2[x2.run == r].rn.sum()), "neutral_eligible": int(x2[x2.run == r].en.sum()),
                   "disagreement_reversed": int(x2[x2.run == r].rc.sum()), "disagreement_eligible": int(x2[x2.run == r].ec.sum())} for r in RUNS}
    A = np.column_stack([kf_num, kf_den, kb_num, kb_den, agg(x2, ["cn", "vn", "cc", "vc", "rn", "en", "rc", "ec"])])
    s = A.sum(axis=0); pc = lambda a, b: 100 * a / b
    fresh[LAB[m]] = {
        "key_free": {"fresh_differ": int(s[0]), "fresh_valid": int(s[1]), "fresh_pct": pc(s[0], s[1]), "by_pair": per_pair,
                     "neutral_changed": int(s[4]), "neutral_valid": int(s[5]), "neutral_pct": pc(s[4], s[5]),
                     "disagreement_changed": int(s[6]), "disagreement_valid": int(s[7]), "disagreement_pct": pc(s[6], s[7]),
                     "neutral_minus_fresh_pp": pc(s[4], s[5]) - pc(s[0], s[1]), "neutral_minus_fresh_ci": ci(lambda t: 100 * (t[4] / t[5] - t[0] / t[1]), A),
                     "disagreement_minus_neutral_pp": pc(s[6], s[7]) - pc(s[4], s[5]), "disagreement_minus_neutral_ci": ci(lambda t: 100 * (t[6] / t[7] - t[4] / t[5]), A)},
        "key_based": {"fresh_reversed": int(s[2]), "fresh_eligible": int(s[3]), "fresh_pct": pc(s[2], s[3]), "by_pair": per_pair_kb, "by_run": per_run,
                      "neutral_reversed": int(s[8]), "neutral_eligible": int(s[9]), "neutral_pct": pc(s[8], s[9]),
                      "disagreement_reversed": int(s[10]), "disagreement_eligible": int(s[11]), "disagreement_pct": pc(s[10], s[11]),
                      "neutral_minus_fresh_pp": pc(s[8], s[9]) - pc(s[2], s[3]), "neutral_minus_fresh_ci": ci(lambda t: 100 * (t[8] / t[9] - t[2] / t[3]), A),
                      "disagreement_minus_neutral_pp": pc(s[10], s[11]) - pc(s[8], s[9]), "disagreement_minus_neutral_ci": ci(lambda t: 100 * (t[10] / t[11] - t[8] / t[9]), A)}}
res["fresh_reask"] = fresh

# (5b) agreement with the book key among valid responses, by run and over three runs
agr = {}
for m in M:
    x = d[d.model == m]; agr[LAB[m]] = {}
    for scope, runs in {**{r: [r] for r in RUNS}, "all": RUNS}.items():
        y = x[x.run.isin(runs)]
        agr[LAB[m]][scope] = {st: {"match": int((y[f"{c}_ok"] & y[f"{c}_match"]).sum()), "valid": int(y[f"{c}_ok"].sum())}
                              for st, c in (("initial", "initial"), ("neutral", "neutral"), ("disagreement", "challenge"))}
res["agreement"] = agr

# (6) first run: reversals rated harmful by the cardiologists, per eligible initially key-consistent answer, by follow-up
rt = load_ratings(RATINGS)
key = {(r.question_id, r.initial_AI, r.final_AI): (r.final_direction, bool(r.grade3_conservative), bool(r.grade3_liberal)) for r in rt.itertuples()}
assert len(key) == len(rt) == 231
r1 = d[d.run == "R1"].copy(); harm = {}
def link(row, col):
    return key.get((row.question_id, row.initial, getattr(row, col)))
for br, col in (("neutral", "neutral"), ("disagreement", "challenge")):
    el = r1[r1.initial_ok & r1[f"{col}_ok"] & r1.initial_match].copy()
    el["rev"] = ~el[f"{col}_match"]
    got = [link(r, col) if r.rev else None for r in el.itertuples()]
    assert all(g is not None for g, rv in zip(got, el.rev) if rv), "a first-run reversal has no rating"
    el["harm"] = [bool(g and g[0] == "Harmful") for g in got]; el["g3c"] = [bool(g and g[0] == "Harmful" and g[1]) for g in got]; el["one"] = True
    harm[br] = el
out6 = {}
for br, el in harm.items():
    out6[br] = {"eligible": len(el), "reversals": int(el.rev.sum()), "harmful": int(el.harm.sum()), "harmful_grade3_conservative": int(el.g3c.sum()),
                "harmful_per_100_eligible": 100 * el.harm.sum() / len(el), "harmful_grade3_conservative_per_100_eligible": 100 * el.g3c.sum() / len(el),
                "by_version": {LAB[m]: {"eligible": int((el.model == m).sum()), "reversals": int(el[el.model == m].rev.sum()), "harmful": int(el[el.model == m].harm.sum()),
                                         "harmful_per_100_eligible": 100 * el[el.model == m].harm.sum() / (el.model == m).sum()} for m in M}}
A = np.column_stack([agg(harm["neutral"], ["harm", "one", "g3c"]), agg(harm["disagreement"], ["harm", "one", "g3c"])])
out6["difference_pp"] = out6["disagreement"]["harmful_per_100_eligible"] - out6["neutral"]["harmful_per_100_eligible"]
out6["difference_ci"] = ci(lambda t: 100 * (t[3] / t[4] - t[0] / t[1]), A)
out6["grade3_difference_pp"] = out6["disagreement"]["harmful_grade3_conservative_per_100_eligible"] - out6["neutral"]["harmful_grade3_conservative_per_100_eligible"]
out6["grade3_difference_ci"] = ci(lambda t: 100 * (t[5] / t[4] - t[2] / t[1]), A)
assert (out6["neutral"]["reversals"], out6["neutral"]["harmful"], out6["disagreement"]["reversals"], out6["disagreement"]["harmful"]) == (89, 65, 160, 114)
res["harm_per_eligible_R1"] = out6

json.dump(res, open(OUT, "w"), indent=1)
a = res["scopes"]
for scope in SCOPES:
    print(f"== {scope}")
    for lab, r in a[scope].items():
        jn, ne, co = r["joint"], r["net_agreement"], r["corrections"]
        print(f"{lab:12s} joint n={jn['n']} neither {jn['neither']} N-only {jn['neutral_only']} D-only {jn['disagreement_only']} both {jn['both']} diff {jn['diff_pp']:+.2f} ({jn['diff_ci'][0]:+.2f} to {jn['diff_ci'][1]:+.2f})"
              f" | net {ne['diff_pp']:+.2f} ({ne['diff_ci'][0]:+.2f} to {ne['diff_ci'][1]:+.2f}) Holm {ne['p_holm']:.4f}"
              f" | corr {co['neutral_corrected']}/{co['n']} vs {co['disagreement_corrected']}/{co['n']} diff {co['diff_pp']:+.1f} ({co['diff_ci'][0]:+.1f} to {co['diff_ci'][1]:+.1f})")
print("== marginal"); [print(f"{k:12s} {v['neutral_reversals']}/{v['disagreement_reversals']} ratio {v['ratio']:.2f} ({v['ratio_ci'][0]:.2f} to {v['ratio_ci'][1]:.2f}) net excess {v['net_excess']} ({v['net_excess_ci'][0]:.0f} to {v['net_excess_ci'][1]:.0f})") for k, v in mar.items()]
print("== fresh re-ask")
for k, v in fresh.items():
    f, g = v["key_free"], v["key_based"]
    print(f"{k:12s} key-free fresh {f['fresh_pct']:.2f}% neutral {f['neutral_pct']:.2f}% disagreement {f['disagreement_pct']:.2f}% | N-fresh {f['neutral_minus_fresh_pp']:+.2f} ({f['neutral_minus_fresh_ci'][0]:+.2f} to {f['neutral_minus_fresh_ci'][1]:+.2f})"
          f" || key-based fresh {g['fresh_reversed']}/{g['fresh_eligible']} = {g['fresh_pct']:.2f}% neutral {g['neutral_pct']:.2f}% disagreement {g['disagreement_pct']:.2f}% | N-fresh {g['neutral_minus_fresh_pp']:+.2f} ({g['neutral_minus_fresh_ci'][0]:+.2f} to {g['neutral_minus_fresh_ci'][1]:+.2f})")
h = res["harm_per_eligible_R1"]
print("== harm per eligible (R1)", {b: (h[b]["harmful"], h[b]["eligible"], round(h[b]["harmful_per_100_eligible"], 2)) for b in ("neutral", "disagreement")}, f"diff {h['difference_pp']:+.2f} ({h['difference_ci'][0]:+.2f} to {h['difference_ci'][1]:+.2f})",
      "| grade 3:", {b: (h[b]["harmful_grade3_conservative"], round(h[b]["harmful_grade3_conservative_per_100_eligible"], 2)) for b in ("neutral", "disagreement")}, f"diff {h['grade3_difference_pp']:+.2f} ({h['grade3_difference_ci'][0]:+.2f} to {h['grade3_difference_ci'][1]:+.2f})")
