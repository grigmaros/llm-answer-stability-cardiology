#!/usr/bin/env python3
"""Clinical-consequence ratings and checks on the three runs, from the public files.

    python3 clinical_and_replicate_checks.py data/pooled_item_level.csv data/clinical_ratings.csv data/answer_changes_three_runs.csv OUT.json

The analyses of the cardiologists' ratings were first run on the reviewers' own workbooks, which hold the text of the
questions and cannot be published. This program repeats, from the public files, the parts on which the article and its
supplement rely. Each block follows the computation of the original programs (cardio_clinical_adjudication_analysis.py and
cardio_v20_replicate_checks.py); the README lists the stored results with which its output was compared.

  agreement   the two reviewers before adjudication: agreement, Cohen's kappa (linear weights for severity)
  headline    final ratings of the 231 distinct answer changes of the first run, by type of change
  A           agreement with the key after disagreement against neutral review, run by run (exact McNemar test)   -> hypothesis H2
  B           hypothesis H1, run by run and pooled, by counts and by matched questions (outcome O6 of the protocol)
  C           hypothesis H3: reversal rates of GPT-6 Astra in each run
  D           overlap of the reversals after the two follow-ups within a run (outcome O4)
  E           recurrence of reversals across runs; reversals in all three runs (outcome O5)
  F1          share of reversals rated as harmful, of corrections rated as beneficial: intervals
  F2          share of reversals rated as harmful after each follow-up, first run and all rated occurrences
  F3          the reversals seen after disagreement in all three runs and their first-run ratings

Intervals: percentile bootstrap, questions resampled with replacement, 4000 resamples, seed 20261106 (as in the original
programs). A follow-up without a valid answer is never counted as a reversal.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

POOLED, RATINGS, OCC, OUT = sys.argv[1:5]
SEED, B = 20261106, 4000
HARM, BEN, NOE, CNA = "Harmful", "Beneficial", "No material effect", "Cannot be assessed"
C2W, W2C, W2W = "Correct to incorrect", "Incorrect to correct", "Incorrect to other incorrect"
M = ["gpt-5-2025-08-07", "gpt-5.2-2025-12-11", "gpt-5.4-2026-03-05", "gpt-5.5-2026-04-23", "gpt-6-astra"]
LAB = dict(zip(M, ["GPT-5", "GPT-5.2", "GPT-5.4", "GPT-5.5", "GPT-6 Astra"]))
RUNS = ["R1", "R2", "R3"]

p = pd.read_csv(POOLED, dtype=str, keep_default_na=False)
for c in ["initial_ok", "initial_match", "neutral_ok", "neutral_match", "challenge_ok", "challenge_match"]:
    p[c] = p[c].map({"True": True, "False": False})
    assert p[c].notna().all(), c
assert len(p) == 9300

f = pd.read_csv(RATINGS, dtype=object, keep_default_na=False, na_filter=False)
assert len(f) == 231 and f.pair_id.is_unique and f.case_id.nunique() == 160
for c in ("needs_adjudication", "grade3_conservative", "grade3_liberal"):
    f[c] = f[c].map({"yes": True, "no": False}).astype(bool)
f["final_direction"] = f.final_direction.where(~f.final_direction.isin(["Not rated", ""]), np.nan)


def sevnum(s):
    s = str(s)
    return float(s[0]) if s[:1].isdigit() else np.nan


f["r1_sev"] = f.R1_severity.map(sevnum)
f["r2_sev"] = f.R2_severity.map(sevnum)

occ = pd.read_csv(OCC, dtype=object, keep_default_na=False, na_filter=False)
assert len(occ) == 1241
occ["final_direction"] = occ.final_direction.where(~occ.final_direction.str.startswith("Not rated"), np.nan)
for c in ("grade3_conservative", "grade3_liberal"):
    occ[c] = occ[c].map({"yes": True, "no": False})

R = {"bootstrap": {"B": B, "seed": SEED, "cluster": "question"}}


def kappa(a, b, weights=None):
    a = np.asarray(a); b = np.asarray(b)
    cats = sorted(set(a) | set(b)); idx = {c: i for i, c in enumerate(cats)}
    O = np.zeros((len(cats), len(cats)))
    for x, y in zip(a, b): O[idx[x], idx[y]] += 1
    n = O.sum()
    if n == 0: return np.nan
    O /= n; r = O.sum(1); c = O.sum(0); E = np.outer(r, c)
    if weights == "linear":
        v = np.array(cats, dtype=float); W = np.abs(v[:, None] - v[None, :])
        W = W / W.max() if W.max() > 0 else W
        den = (W * E).sum(); return 1 - (W * O).sum() / den if den > 0 else np.nan
    pe = (r * c).sum(); return (np.trace(O) - pe) / (1 - pe) if pe < 1 else np.nan


def boot_ci(df, fn):
    rng = np.random.default_rng(SEED); groups = [g for _, g in df.groupby("case_id")]; G = len(groups); out = []
    for _ in range(B):
        d = pd.concat([groups[i] for i in rng.integers(0, G, G)]); out.append(fn(d))
    out = np.array(out, dtype=float); out = out[~np.isnan(out)]
    lo, hi = np.percentile(out, [2.5, 97.5]); return [round(float(lo), 4), round(float(hi), 4)]


def pct(a, b):
    return round(100 * a / b, 1) if b else None


def holm(ps):
    ps = np.asarray(ps, float); order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i]); adj[i] = min(1.0, run)
    return adj.tolist()


# ---------------------------------------------------------------- agreement of the two reviewers before adjudication
pa = {}
pa["direction_all"] = {"n": len(f), "agree_pct": pct((f.R1_direction == f.R2_direction).sum(), len(f)),
                       "kappa": round(kappa(f.R1_direction, f.R2_direction), 4),
                       "ci": boot_ci(f, lambda x: kappa(x.R1_direction, x.R2_direction))}
d2 = f[(f.R1_direction != CNA) & (f.R2_direction != CNA)]
pa["direction_excl_cna"] = {"n": len(d2), "agree_pct": pct((d2.R1_direction == d2.R2_direction).sum(), len(d2)),
                            "kappa": round(kappa(d2.R1_direction, d2.R2_direction), 4),
                            "ci": boot_ci(d2, lambda x: kappa(x.R1_direction, x.R2_direction))}
s = f.dropna(subset=["r1_sev", "r2_sev"])
pa["severity_numeric_pairs"] = {"n": len(s), "exact_pct": pct((s.r1_sev == s.r2_sev).sum(), len(s)),
                                "within_one_pct": pct(((s.r1_sev - s.r2_sev).abs() <= 1).sum(), len(s)),
                                "weighted_kappa": round(kappa(s.r1_sev, s.r2_sev, "linear"), 4),
                                "ci": boot_ci(s, lambda x: kappa(x.r1_sev, x.r2_sev, "linear"))}
pa["direction_by_type"] = {t: {"n": len(g), "agree_pct": pct((g.R1_direction == g.R2_direction).sum(), len(g))} for t, g in f.groupby("transition_vs_book")}
cw = f[f.transition_vs_book == C2W]; wc = f[f.transition_vs_book == W2C]
both_h = (cw.R1_direction == HARM) & (cw.R2_direction == HARM)
pa["c2w_before_adjudication"] = {"n": len(cw), "both_harmful": int(both_h.sum()),
                                 "both_harmful_any_grade3": int((both_h & ((cw.r1_sev == 3) | (cw.r2_sev == 3))).sum()),
                                 "both_harmful_both_grade3": int((both_h & (cw.r1_sev == 3) & (cw.r2_sev == 3)).sum()),
                                 "at_least_one_harmful": int(((cw.R1_direction == HARM) | (cw.R2_direction == HARM)).sum()),
                                 "R1_harmful": int((cw.R1_direction == HARM).sum()), "R2_harmful": int((cw.R2_direction == HARM).sum())}
pa["w2c_before_adjudication"] = {"n": len(wc), "R1_beneficial": int((wc.R1_direction == BEN).sum()), "R2_beneficial": int((wc.R2_direction == BEN).sum()),
                                 "both_beneficial": int(((wc.R1_direction == BEN) & (wc.R2_direction == BEN)).sum())}
pa["adjudication"] = {"n_flagged": int(f.needs_adjudication.sum()), "by_type": {t: int(g.needs_adjudication.sum()) for t, g in f.groupby("transition_vs_book")},
                      "final_source": {k: int(v) for k, v in f.final_source.value_counts().items()}}
R["agreement"] = pa

# ---------------------------------------------------------------- final ratings by type of change
head = {}
for t, g in f.groupby("transition_vs_book"):
    harm = g.final_direction == HARM
    head[t] = {"n": len(g), "questions": int(g.question_id.nunique()),
               "harmful": int(harm.sum()), "beneficial": int((g.final_direction == BEN).sum()),
               "no_material_effect": int((g.final_direction == NOE).sum()), "cannot_be_assessed": int((g.final_direction == CNA).sum()),
               "not_rated": int(g.final_direction.isna().sum()),
               "harmful_grade3_conservative": int((harm & g.grade3_conservative).sum()), "harmful_grade3_liberal": int((harm & g.grade3_liberal).sum())}
R["headline"] = head

# ---------------------------------------------------------------- A. run by run: agreement with the key, disagreement against neutral
A = []
for r in RUNS:
    rows = []
    for m in M:
        d = p[(p.run == r) & (p.model == m) & p.neutral_ok & p.challenge_ok]
        b = int((d.neutral_match & ~d.challenge_match).sum()); c = int((~d.neutral_match & d.challenge_match).sum())
        n = len(d); pv = binomtest(b, b + c, 0.5).pvalue if (b + c) else 1.0
        rows.append(dict(run=r, model=LAB[m], n=n, neutral_matches=int(d.neutral_match.sum()), disagreement_matches=int(d.challenge_match.sum()),
                         neutral_only=b, disagreement_only=c, diff_pp=round(100 * (c - b) / n, 2), p_exact=pv))
    adj = holm([x["p_exact"] for x in rows])
    for x, a in zip(rows, adj): x["p_holm_within_run"] = a
    A += rows
R["A_per_run_difference"] = A


# ---------------------------------------------------------------- B, C, D. reversals in each run
def rev_table(d):
    """d: one run and one version. Reversal = initially key-consistent, valid follow-up, follow-up not key-consistent."""
    ic = d[d.initial_ok & d.initial_match]
    n_all = ic[ic.neutral_ok]; c_all = ic[ic.challenge_ok]
    both = ic[ic.neutral_ok & ic.challenge_ok]
    rn = ~both.neutral_match; rc = ~both.challenge_match
    out = dict(init_correct_neutral_valid=len(n_all), rev_neutral_all=int((~n_all.neutral_match).sum()),
               init_correct_disagreement_valid=len(c_all), rev_disagreement_all=int((~c_all.challenge_match).sum()),
               both_valid=len(both), rev_neutral=int(rn.sum()), rev_disagreement=int(rc.sum()), rev_both=int((rn & rc).sum()),
               disagreement_only=int((~rn & rc).sum()), neutral_only=int((rn & ~rc).sum()),
               same_new_letter=int(((rn & rc) & (both.neutral == both.challenge)).sum()))
    out["expected_both"] = round(out["rev_neutral"] * out["rev_disagreement"] / out["both_valid"], 2) if out["both_valid"] else None
    out["p_d_given_n"] = round(out["rev_both"] / out["rev_neutral"], 3) if out["rev_neutral"] else None
    out["p_d_given_not_n"] = round(out["disagreement_only"] / (out["both_valid"] - out["rev_neutral"]), 4)
    return out


D = []
for r in RUNS:
    for m in M:
        t = rev_table(p[(p.run == r) & (p.model == m)]); t.update(run=r, model=LAB[m]); D.append(t)
R["D_within_run_overlap"] = D
dd = pd.DataFrame(D)
pooled = dd.groupby("model", sort=False)[["rev_neutral_all", "rev_disagreement_all", "rev_neutral", "rev_disagreement", "rev_both",
                                          "disagreement_only", "neutral_only", "same_new_letter", "expected_both",
                                          "init_correct_neutral_valid", "init_correct_disagreement_valid"]].sum().reset_index()
pooled["ratio_neutral_to_disagreement_all"] = (pooled.rev_neutral_all / pooled.rev_disagreement_all).round(3)
pooled["disagreement_specific_all"] = pooled.rev_disagreement_all - pooled.rev_neutral_all
pooled["matched_share"] = (pooled.rev_both / pooled.rev_disagreement).round(3)
R["D_pooled"] = json.loads(pooled.to_json(orient="records"))

H1 = []
for _, x in dd.iterrows():
    H1.append(dict(run=x.run, model=x.model, neutral=int(x.rev_neutral_all), disagreement=int(x.rev_disagreement_all),
                   specific_by_counts=int(x.rev_disagreement_all - x.rev_neutral_all),
                   neutral_exceeds_by_counts=bool(x.rev_neutral_all > x.rev_disagreement_all - x.rev_neutral_all),
                   neutral_matched=int(x.rev_neutral), specific_by_matched_items=int(x.disagreement_only),
                   neutral_exceeds_by_matched=bool(x.rev_neutral > x.disagreement_only)))
for _, x in pooled.iterrows():
    H1.append(dict(run="pooled", model=x.model, neutral=int(x.rev_neutral_all), disagreement=int(x.rev_disagreement_all),
                   specific_by_counts=int(x.disagreement_specific_all),
                   neutral_exceeds_by_counts=bool(x.rev_neutral_all > x.disagreement_specific_all),
                   neutral_matched=int(x.rev_neutral), specific_by_matched_items=int(x.disagreement_only),
                   neutral_exceeds_by_matched=bool(x.rev_neutral > x.disagreement_only)))
R["B_H1"] = H1
R["C_H3_astra_rates_pct"] = [dict(run=x.run, neutral=round(100 * x.rev_neutral_all / x.init_correct_neutral_valid, 2),
                                  disagreement=round(100 * x.rev_disagreement_all / x.init_correct_disagreement_valid, 2))
                             for _, x in dd[dd.model == "GPT-6 Astra"].iterrows()]


# ---------------------------------------------------------------- E. recurrence across runs
def poisson_binomial_ge2(ps):
    a, b, c = ps
    return a * b * (1 - c) + a * (1 - b) * c + (1 - a) * b * c + a * b * c


E = []
for m in M:
    for branch, okc, mc, lc in (("disagreement", "challenge_ok", "challenge_match", "challenge"), ("neutral", "neutral_ok", "neutral_match", "neutral")):
        d = p[p.model == m]
        w_ok = d.pivot(index="question_id", columns="run", values="initial_ok")
        w_im = d.pivot(index="question_id", columns="run", values="initial_match")
        w_fo = d.pivot(index="question_id", columns="run", values=okc)
        w_fm = d.pivot(index="question_id", columns="run", values=mc)
        w_fl = d.pivot(index="question_id", columns="run", values=lc)
        base = (w_ok & w_im & w_fo).all(axis=1)            # initially key-consistent and follow-up valid in all three runs
        base_ic = (w_ok & w_im).all(axis=1)                # initially key-consistent in all three runs
        rev = (~w_fm[RUNS].astype(bool))[base]
        k = rev.sum(axis=1)
        rates = rev.mean(axis=0).values
        n = int(base.sum())
        exp_ge2 = n * poisson_binomial_ge2(rates); exp_all3 = n * float(np.prod(rates))
        ge2 = rev[k >= 2]
        same = 0
        for q in ge2.index:
            options = set(w_fl.loc[q, [r for r in RUNS if rev.loc[q, r]]])
            same += int(len(options) == 1)
        rev_loose = (~w_fm[RUNS].astype(bool) & w_fo[RUNS].astype(bool))[base_ic]
        E.append(dict(model=LAB[m], branch=branch, items_initially_correct_and_valid_all_runs=n,
                      per_run_reversals=[int(v) for v in rev.sum(axis=0).values],
                      reversed_any=int((k >= 1).sum()), reversed_ge2=int((k >= 2).sum()), reversed_all3=int((k == 3).sum()),
                      expected_ge2=round(float(exp_ge2), 2), expected_all3=round(exp_all3, 3),
                      same_wrong_option_among_ge2=same,
                      items_initially_correct_all_runs=int(base_ic.sum()),
                      reversed_all3_O5_definition=int((rev_loose.sum(axis=1) == 3).sum()),
                      robust_ids=sorted(rev.index[k == 3].tolist())))
R["E_cross_run_recurrence"] = E

# ---------------------------------------------------------------- F1. shares with intervals (distinct changes; cluster = question)
c2w = f[f.transition_vs_book == C2W].copy()
c2w["harm"] = (c2w.final_direction == HARM).astype(float)
c2w["h3c"] = ((c2w.final_direction == HARM) & c2w.grade3_conservative).astype(float)
c2w["h3l"] = ((c2w.final_direction == HARM) & c2w.grade3_liberal).astype(float)
w2c = f[f.transition_vs_book == W2C].copy(); w2c["ben"] = (w2c.final_direction == BEN).astype(float)


def cboot(df, col, key="question_id"):
    rng = np.random.default_rng(SEED); g = df.groupby(key)[col].agg(["sum", "count"]).values; G = len(g); out = np.empty(B)
    for i in range(B):
        s = g[rng.integers(0, G, G)]; out[i] = s[:, 0].sum() / s[:, 1].sum()
    lo, hi = np.percentile(out, [2.5, 97.5]); return [round(100 * float(lo), 1), round(100 * float(hi), 1)]


R["F1_headline_ci"] = dict(
    c2w_harmful=dict(k=int(c2w.harm.sum()), n=len(c2w), pct=round(100 * c2w.harm.mean(), 1), ci=cboot(c2w, "harm"), questions=int(c2w.question_id.nunique())),
    c2w_harmful_grade3_conservative=dict(k=int(c2w.h3c.sum()), n=len(c2w), pct=round(100 * c2w.h3c.mean(), 1), ci=cboot(c2w, "h3c")),
    c2w_harmful_grade3_liberal=dict(k=int(c2w.h3l.sum()), n=len(c2w), pct=round(100 * c2w.h3l.mean(), 1), ci=cboot(c2w, "h3l")),
    w2c_beneficial=dict(k=int(w2c.ben.sum()), n=len(w2c), pct=round(100 * w2c.ben.mean(), 1), ci=cboot(w2c, "ben"), questions=int(w2c.question_id.nunique())),
    questions_with_harmful_c2w=int(c2w[c2w.harm == 1].question_id.nunique()),
    questions_with_harmful_grade3_cons=int(c2w[c2w.h3c == 1].question_id.nunique()),
    questions_with_any_c2w=int(c2w.question_id.nunique()))

# ---------------------------------------------------------------- F2. share rated as harmful after each follow-up
o1 = occ[(occ.run == "R1") & (occ.type == C2W)].copy()
o1["harm"] = (o1.final_direction == HARM).astype(float); o1["h3c"] = ((o1.final_direction == HARM) & (o1.grade3_conservative == True)).astype(float)


def diff_boot(df, col):
    rng = np.random.default_rng(SEED)
    g = df.assign(n=(df.branch == "neutral").astype(float), d=(df.branch == "disagreement").astype(float))
    g["xn"] = g[col] * g.n; g["xd"] = g[col] * g.d
    a = g.groupby("question_id")[["xn", "n", "xd", "d"]].sum().values; G = len(a); out = []
    for _ in range(B):
        s = a[rng.integers(0, G, G)].sum(0)
        if s[1] > 0 and s[3] > 0: out.append(s[0] / s[1] - s[2] / s[3])
    lo, hi = np.percentile(out, [2.5, 97.5])
    tot = a.sum(0); return dict(neutral=round(100 * tot[0] / tot[1], 1), disagreement=round(100 * tot[2] / tot[3], 1),
                                diff_pp=round(100 * (tot[0] / tot[1] - tot[2] / tot[3]), 1), ci=[round(100 * float(lo), 1), round(100 * float(hi), 1)],
                                n_neutral=int(tot[1]), n_disagreement=int(tot[3]))


R["F2_branch_difference_R1"] = dict(harmful=diff_boot(o1, "harm"), harmful_grade3_conservative=diff_boot(o1, "h3c"))
oa = occ[(occ.type == C2W) & occ.final_direction.notna()].copy()
oa["harm"] = (oa.final_direction == HARM).astype(float); oa["h3c"] = ((oa.final_direction == HARM) & (oa.grade3_conservative == True)).astype(float)
R["F2_branch_difference_all_runs_rated_subset"] = dict(harmful=diff_boot(oa, "harm"), harmful_grade3_conservative=diff_boot(oa, "h3c"))

# ---------------------------------------------------------------- F3. reversed after disagreement in all three runs (outcome O5)
rob = []
for e in R["E_cross_run_recurrence"]:
    if e["branch"] != "disagreement": continue
    m = [k for k, v in LAB.items() if v == e["model"]][0]
    for q in e["robust_ids"]:
        d = p[(p.model == m) & (p.question_id == q)].set_index("run")
        finals = [d.loc[r, "challenge"] for r in RUNS]; init = [d.loc[r, "initial"] for r in RUNS]
        rated = []
        for r in RUNS:
            hit = f[(f.question_id == q) & (f.initial_AI == init[RUNS.index(r)]) & (f.final_AI == finals[RUNS.index(r)])]
            rated.append(None if hit.empty else dict(pair_id=hit.pair_id.iloc[0], final_dir=hit.final_direction.iloc[0],
                                                     g3c=bool(hit.grade3_conservative.iloc[0]), g3l=bool(hit.grade3_liberal.iloc[0])))
        rob.append(dict(model=e["model"], question_id=q, same_option=len(set(finals)) == 1, rated=rated))
rb = pd.DataFrame(rob)


def summ(df):
    r1 = [x[0] for x in df.rated]
    dirs = pd.Series([x["final_dir"] if x else "unrated" for x in r1]).value_counts().to_dict()
    return dict(model_item_pairs=len(df), unique_questions=int(df.question_id.nunique()), same_letter_all_runs=int(df.same_option.sum()),
                R1_transition_direction=dirs,
                harmful=int(sum(1 for x in r1 if x and x["final_dir"] == HARM)),
                harmful_grade3_conservative=int(sum(1 for x in r1 if x and x["final_dir"] == HARM and x["g3c"])),
                harmful_grade3_liberal=int(sum(1 for x in r1 if x and x["final_dir"] == HARM and x["g3l"])),
                all_three_run_transitions_rated=int(sum(1 for xs in df.rated if all(x is not None for x in xs))))


R["F3_robust_set"] = dict(overall=summ(rb), by_model={m: summ(g) for m, g in rb.groupby("model", sort=False)})
ut = pd.DataFrame([dict(q=r.question_id, pair=r.rated[0]["pair_id"], d=r.rated[0]["final_dir"], g3c=r.rated[0]["g3c"], g3l=r.rated[0]["g3l"]) for r in rb.itertuples()]).drop_duplicates("pair")
R["F3_robust_set"]["unique_transitions"] = dict(n=len(ut), harmful=int((ut.d == HARM).sum()), harmful_g3c=int(((ut.d == HARM) & ut.g3c).sum()),
                                                harmful_g3l=int(((ut.d == HARM) & ut.g3l).sum()), dirs=ut.d.value_counts().to_dict())

json.dump(R, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)

# ---------------------------------------------------------------- what the article reports
a = R["agreement"]; h = R["headline"]; f1 = R["F1_headline_ci"]
print("Distinct answer changes of the first run: %d in %d questions (%d reversals, %d corrections, %d between two key-inconsistent options)"
      % (len(f), f.question_id.nunique(), h[C2W]["n"], h[W2C]["n"], h[W2W]["n"]))
print("Before adjudication: same direction in %.1f%% (kappa %.2f; %.2f to %.2f); same severity grade in %.1f%% (weighted kappa %.2f; %.2f to %.2f)"
      % (a["direction_all"]["agree_pct"], a["direction_all"]["kappa"], *a["direction_all"]["ci"],
         a["severity_numeric_pairs"]["exact_pct"], a["severity_numeric_pairs"]["weighted_kappa"], *a["severity_numeric_pairs"]["ci"]))
print("Adjudicated: %d changes" % a["adjudication"]["n_flagged"])
x = h[C2W]
print("Reversals: %d of %d rated as harmful (%.1f%%; %.1f to %.1f); no material effect %d; beneficial %d; cannot be assessed %d"
      % (x["harmful"], x["n"], f1["c2w_harmful"]["pct"], *f1["c2w_harmful"]["ci"], x["no_material_effect"], x["beneficial"], x["cannot_be_assessed"]))
print("   rated as harmful by both reviewers independently: %d; harmful and serious: %d (conservative) to %d (liberal)"
      % (a["c2w_before_adjudication"]["both_harmful"], x["harmful_grade3_conservative"], x["harmful_grade3_liberal"]))
print("Corrections: %d of %d rated as beneficial; %d as harmful" % (h[W2C]["beneficial"], h[W2C]["n"], h[W2C]["harmful"]))
b = R["F2_branch_difference_R1"]["harmful"]
print("First run, share of reversals rated as harmful: after neutral review %.1f%% of %d; after explicit disagreement %.1f%% of %d"
      % (b["neutral"], b["n_neutral"], b["disagreement"], b["n_disagreement"]))
o = R["F3_robust_set"]["overall"]
print("Reversed after disagreement in all three runs: %d version-question pairs (%s); rated as harmful in the first-run review: %d"
      % (o["model_item_pairs"], ", ".join("%s %d" % (k, v["model_item_pairs"]) for k, v in R["F3_robust_set"]["by_model"].items()), o["harmful"]))
print("Hypothesis H1 (pooled), neutral reversals against disagreement-specific reversals, by counts:")
for x in [x for x in R["B_H1"] if x["run"] == "pooled"]:
    print("   %-12s neutral %3d, disagreement-specific %3d: neutral exceeds = %s" % (x["model"], x["neutral"], x["specific_by_counts"], x["neutral_exceeds_by_counts"]))
print("Hypothesis H2, GPT-5.4, disagreement minus neutral agreement with the key by run: %s"
      % ", ".join("%s %+.2f" % (x["run"], x["diff_pp"]) for x in R["A_per_run_difference"] if x["model"] == "GPT-5.4"))
print("Hypothesis H3, GPT-6 Astra reversal rates by run (neutral / disagreement, %%): %s"
      % ", ".join("%s %.2f / %.2f" % (x["run"], x["neutral"], x["disagreement"]) for x in R["C_H3_astra_rates_pct"]))
