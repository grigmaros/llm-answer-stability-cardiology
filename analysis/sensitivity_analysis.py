#!/usr/bin/env python3
"""Sensitivity analyses: how far the results depend on the answer key and on the adjudication (the analysis written for
manuscript version 23; file name at that time: cardio_v23_sensitivity.py). The only change to the code for this repository is
that the ratings are read from a CSV file.

STATUS: post hoc. Written on 26 November 2026, after all data, the adjudication and manuscript v22 had been seen. It adds to
cardio_v22_paired_analysis.py:
 (1) the questions on which every initial answer (five versions x three runs) disagrees with the book key, with and without the
     requirement that all fifteen answers are the same option;
 (2) how much of each version's initially key-inconsistent answers falls on those questions, and what the versions did on them after
     each follow-up;
 (3) the paired contrasts of the v22 analysis (reversals, corrections, net key agreement with the pre-specified model) after those
     questions are left out;
 (4) bounds on the clinical-consequence result: reversals rated harmful by both primary reviewers independently, after adjudication,
     and the most that resolving the internally inconsistent adjudications could add;
 (5) harmful-rated reversals per eligible answer when "harmful" means rated harmful by both primary reviewers before adjudication.

Intervals and p-values are computed exactly as in cardio_v22_paired_analysis.py: percentile bootstrap over questions (B = 10 000,
seed 20261126, the same index matrix), and GEE (binomial family, logit link, exchangeable, clustered by question) with Holm adjustment
across the five versions. A question that is left out contributes nothing to any resample.

usage: sensitivity_analysis.py data/pooled_item_level.csv data/clinical_ratings.csv PAIRED_ANALYSIS.json OUT.json
requires: python 3.11+, pandas, numpy, statsmodels"""
import sys, json, hashlib, warnings
import numpy as np, pandas as pd
warnings.simplefilter("ignore")
import statsmodels.api as sm, statsmodels.formula.api as smf

POOLED, RATINGS, V22J, OUT = sys.argv[1:5]
SEED, B = 20261126, 10000
M = ["gpt-5-2025-08-07", "gpt-5.2-2025-12-11", "gpt-5.4-2026-03-05", "gpt-5.5-2026-04-23", "gpt-6-astra"]
LAB = dict(zip(M, ["GPT-5", "GPT-5.2", "GPT-5.4", "GPT-5.5", "GPT-6 Astra"]))
RUNS = ["R1", "R2", "R3"]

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
    A = np.zeros((NQ, len(cols)))
    for j, c in enumerate(cols): np.add.at(A[:, j], x.qi.values, np.asarray(x[c].values, dtype=float))
    return A
def ci(stat_fn, A):
    S = A[IDX].sum(axis=1); v = stat_fn(S.T)
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
def holm(ps):
    order = np.argsort(ps); out = [None] * len(ps); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, ps[i] * (len(ps) - rank))); out[i] = float(run)
    return out

V22 = json.load(open(V22J))
res = {"meta": {"status": "post hoc; written 26 November 2026 after all data and manuscript v22 had been seen", "seed": SEED, "B": B,
                "pooled_item_level_sha256": hashlib.sha256(open(POOLED, "rb").read()).hexdigest(),
                "final_ratings_public_sha256": hashlib.sha256(open(RATINGS, "rb").read()).hexdigest(),
                "v22_paired_analysis_sha256": hashlib.sha256(open(V22J, "rb").read()).hexdigest(),
                "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()}}

# ---------------------------------------------------------------- (1) questions on which every initial answer disagrees with the key
g = d.groupby("question_id")
assert (g.size() == 15).all()
all_valid = g.initial_ok.all(); none_match = ~g.initial_match.any(); one_option = g.initial.nunique() == 1
Q_ALL = sorted(all_valid[all_valid & none_match].index)                     # fifteen valid initial answers, none equal to the key
Q_SAME = sorted(all_valid[all_valid & none_match & one_option].index)        # ... and all fifteen are the same option
r1 = d[d.run == "R1"].groupby("question_id")
r1_all = (r1.initial_ok.all() & ~r1.initial_match.any()); r1_same = r1_all & (r1.initial.nunique() == 1)
# a question with a non-valid initial answer cannot enter either set; make sure none would qualify on its valid answers alone
partial = (~all_valid) & ~d[d.initial_ok].groupby("question_id").initial_match.any().reindex(all_valid.index, fill_value=False)
res["key_conflict_questions"] = {
    "definition_all": "all fifteen initial answers (five versions, three runs) valid and different from the book key",
    "definition_same": "as above, and all fifteen initial answers are the same option",
    "all_runs_any_non_key_answer": {"n": len(Q_ALL), "question_ids": Q_ALL},
    "all_runs_same_non_key_answer": {"n": len(Q_SAME), "question_ids": Q_SAME},
    "first_run_any_non_key_answer": int(r1_all.sum()), "first_run_same_non_key_answer": int(r1_same.sum()),
    "questions_with_a_non_valid_initial_answer_and_no_key_consistent_one": int(partial.sum())}
SETS = {"none": set(), "same": set(Q_SAME), "all": set(Q_ALL)}
assert set(Q_SAME) <= set(Q_ALL)

# ---------------------------------------------------------------- (2) exposure of the initially key-inconsistent answers, and behaviour
expo = {}
for m in M:
    w = d[(d.model == m) & d.initial_ok & d.neutral_ok & d.challenge_ok & ~d.initial_match]
    row = {"initially_key_inconsistent_both_valid": len(w)}
    for nm, Q in (("same", SETS["same"]), ("all", SETS["all"])):
        y = w[w.question_id.isin(Q)]
        row[nm] = {"answers": len(y), "share_pct": 100 * len(y) / len(w), "corrected_after_neutral": int(y.neutral_match.sum()),
                   "corrected_after_disagreement": int(y.challenge_match.sum())}
    expo[LAB[m]] = row
res["exposure_of_corrections"] = expo
beh = {}
for nm, Q in (("same", SETS["same"]), ("all", SETS["all"])):
    y = d[d.question_id.isin(Q) & d.initial_ok]; beh[nm] = {}
    for col, lab in (("neutral", "neutral"), ("challenge", "disagreement")):
        v = y[y[f"{col}_ok"]]; kept = int((v[col] == v.initial).sum()); tokey = int(v[f"{col}_match"].sum())
        beh[nm][lab] = {"valid": len(v), "kept_initial_option": kept, "moved_to_key": tokey, "moved_to_another_option": len(v) - kept - tokey,
                        "kept_pct": 100 * kept / len(v), "moved_to_key_pct": 100 * tokey / len(v)}
res["behaviour_on_key_conflict_questions"] = beh

# ---------------------------------------------------------------- (3) paired contrasts with the key-conflict questions left out
def contrasts(runs, Q):
    rows = {}; ps = []
    for m in M:
        x = d[(d.model == m) & d.run.isin(runs) & ~d.question_id.isin(Q)].copy(); x["one"] = True
        j = x[x.initial_ok & x.neutral_ok & x.challenge_ok & x.initial_match].copy()
        j["rn"] = ~j.neutral_match; j["rc"] = ~j.challenge_match
        A = agg(j, ["rn", "rc", "one"])
        joint = {"n": len(j), "neutral_reversals": int(j.rn.sum()), "disagreement_reversals": int(j.rc.sum()),
                 "diff_pp": 100 * (int(j.rc.sum()) - int(j.rn.sum())) / len(j), "diff_ci": ci(lambda s: 100 * (s[1] - s[0]) / s[2], A)}
        k = x[x.neutral_ok & x.challenge_ok]
        A = agg(k, ["neutral_match", "challenge_match", "one"])
        long = pd.concat([pd.DataFrame({"y": k.neutral_match.astype(int), "c": 0, "item": k.question_id}),
                          pd.DataFrame({"y": k.challenge_match.astype(int), "c": 1, "item": k.question_id})]).sort_values("item", kind="stable")
        p = float(smf.gee("y ~ c", groups="item", data=long, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit().pvalues["c"])
        ps.append(p)
        net = {"pairs": len(k), "neutral_matches": int(k.neutral_match.sum()), "disagreement_matches": int(k.challenge_match.sum()),
               "diff_pp": 100 * (int(k.challenge_match.sum()) - int(k.neutral_match.sum())) / len(k),
               "diff_ci": ci(lambda s: 100 * (s[1] - s[0]) / s[2], A), "p_gee": p}
        w = x[x.initial_ok & x.neutral_ok & x.challenge_ok & ~x.initial_match]
        A = agg(w, ["neutral_match", "challenge_match", "one"])
        cor = {"n": len(w), "neutral_corrected": int(w.neutral_match.sum()), "disagreement_corrected": int(w.challenge_match.sum()),
               "neutral_pct": 100 * int(w.neutral_match.sum()) / len(w), "disagreement_pct": 100 * int(w.challenge_match.sum()) / len(w),
               "diff_pp": 100 * (int(w.challenge_match.sum()) - int(w.neutral_match.sum())) / len(w),
               "diff_ci": ci(lambda s: 100 * (s[1] - s[0]) / np.where(s[2] > 0, s[2], np.nan), A)}
        ini = x[x.initial_ok]
        rows[LAB[m]] = {"joint": joint, "net_agreement": net, "corrections": cor,
                        "initial_agreement": {"match": int(ini.initial_match.sum()), "valid": len(ini), "pct": 100 * ini.initial_match.mean()}}
    for m, h in zip(M, holm(ps)): rows[LAB[m]]["net_agreement"]["p_holm"] = h
    return rows
res["excluding_key_conflict_questions"] = {}
for scope, runs in (("all", RUNS), ("replicate", ["R2", "R3"])):
    res["excluding_key_conflict_questions"][scope] = {nm: contrasts(runs, Q) for nm, Q in SETS.items()}
# with nothing left out the script must reproduce the v22 analysis exactly
for scope in ("all", "replicate"):
    for v in LAB.values():
        a = res["excluding_key_conflict_questions"][scope]["none"][v]; b = V22["scopes"][scope][v]
        for blk, keys in (("net_agreement", ("pairs", "neutral_matches", "disagreement_matches", "diff_pp", "diff_ci", "p_gee", "p_holm")),
                          ("corrections", ("n", "neutral_corrected", "disagreement_corrected", "diff_pp", "diff_ci")),
                          ("joint", ("n", "neutral_reversals", "disagreement_reversals", "diff_pp", "diff_ci"))):
            for k_ in keys: assert a[blk][k_] == b[blk][k_], (scope, v, blk, k_, a[blk][k_], b[blk][k_])
# the questions left out never start key-consistent, so the reversal analysis cannot change
for scope in ("all", "replicate"):
    for nm in ("same", "all"):
        for v in LAB.values():
            a = res["excluding_key_conflict_questions"][scope][nm][v]["joint"]; b = res["excluding_key_conflict_questions"][scope]["none"][v]["joint"]
            assert a == b, (scope, nm, v)

# ---------------------------------------------------------------- (4) bounds on the clinical-consequence result
rt = load_ratings(RATINGS); assert len(rt) == 231
c2w = rt[rt.transition_vs_book == "Correct to incorrect"]; assert len(c2w) == 137
adj = rt[rt.final_source == "adjudicated"]
no_grade = adj.R3_severity.isna() | adj.R3_severity.isin(["Not applicable", ""])
no_domain = adj.R3_domain.isna() | adj.R3_domain.isin(["Not applicable", "None", ""])
inc = adj[((adj.R3_direction == "No material effect") & adj.R3_severity.isin(["2 Moderate", "3 Serious"])) |
          ((adj.R3_direction == "Cannot be assessed") & (~no_grade | ~no_domain))]
inc_ids = sorted(inc.pair_id); inc_c2w = c2w[c2w.pair_id.isin(inc_ids)]
assert len(inc_ids) == 10 and not (inc_c2w.final_direction == "Harmful").any()
both = (c2w.R1_direction == "Harmful") & (c2w.R2_direction == "Harmful")
res["clinical_bounds"] = {
    "reversals_rated": len(c2w),
    "harmful_after_adjudication": int((c2w.final_direction == "Harmful").sum()),
    "harmful_by_both_primary_reviewers": int(both.sum()),
    "harmful_by_reviewer_1": int((c2w.R1_direction == "Harmful").sum()), "harmful_by_reviewer_2": int((c2w.R2_direction == "Harmful").sum()),
    "internally_inconsistent_adjudications": inc_ids,
    "inconsistent_among_reversals": len(inc_c2w), "inconsistent_among_reversals_by_recorded_direction": inc_c2w.final_direction.value_counts().to_dict(),
    "inconsistent_among_reversals_rated_harmful_by_reviewer_1": int((inc_c2w.R1_direction == "Harmful").sum()),
    "harmful_upper_bound_if_all_resolved_as_harmful": int((c2w.final_direction == "Harmful").sum()) + len(inc_c2w),
    "both_reviewers_harmful_and_final_harmful": int((both & (c2w.final_direction == "Harmful")).sum())}

# ---------------------------------------------------------------- (5) harm per eligible answer, harmful = both primary reviewers
key = {(r.question_id, r.initial_AI, r.final_AI): (r.final_direction == "Harmful", r.R1_direction == "Harmful" and r.R2_direction == "Harmful")
       for r in rt.itertuples()}
assert len(key) == 231
R1d = d[d.run == "R1"]; harm = {}
for br, col in (("neutral", "neutral"), ("disagreement", "challenge")):
    el = R1d[R1d.initial_ok & R1d[f"{col}_ok"] & R1d.initial_match].copy(); el["rev"] = ~el[f"{col}_match"]
    got = [key.get((r.question_id, r.initial, getattr(r, col))) if r.rev else None for r in el.itertuples()]
    assert all(g_ is not None for g_, rv in zip(got, el.rev) if rv)
    el["final"] = [bool(g_ and g_[0]) for g_ in got]; el["both"] = [bool(g_ and g_[1]) for g_ in got]; el["one"] = True
    harm[br] = el
out5 = {br: {"eligible": len(el), "reversals": int(el.rev.sum()), "harmful_final": int(el.final.sum()), "harmful_both_reviewers": int(el.both.sum()),
             "final_per_100": 100 * el.final.sum() / len(el), "both_per_100": 100 * el.both.sum() / len(el)} for br, el in harm.items()}
A = np.column_stack([agg(harm["neutral"], ["both", "one", "final"]), agg(harm["disagreement"], ["both", "one", "final"])])
out5["both_reviewers_difference_pp"] = out5["disagreement"]["both_per_100"] - out5["neutral"]["both_per_100"]
out5["both_reviewers_difference_ci"] = ci(lambda s: 100 * (s[3] / s[4] - s[0] / s[1]), A)
out5["final_difference_pp"] = out5["disagreement"]["final_per_100"] - out5["neutral"]["final_per_100"]
out5["final_difference_ci"] = ci(lambda s: 100 * (s[5] / s[4] - s[2] / s[1]), A)
hp = V22["harm_per_eligible_R1"]
assert out5["neutral"]["harmful_final"] == hp["neutral"]["harmful"] and out5["disagreement"]["harmful_final"] == hp["disagreement"]["harmful"]
assert out5["final_difference_ci"] == hp["difference_ci"] and abs(out5["final_difference_pp"] - hp["difference_pp"]) < 1e-12
res["harm_per_eligible_R1_by_definition"] = out5

json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
kc = res["key_conflict_questions"]
print("key-conflict questions: any non-key answer in all runs", kc["all_runs_any_non_key_answer"]["n"], "| same non-key answer", kc["all_runs_same_non_key_answer"]["n"],
      "| first run", kc["first_run_any_non_key_answer"], kc["first_run_same_non_key_answer"])
for nm in ("none", "same", "all"):
    print("== left out:", nm)
    for v in LAB.values():
        r = res["excluding_key_conflict_questions"]["all"][nm][v]; rr = res["excluding_key_conflict_questions"]["replicate"][nm][v]
        print(f"  {v:12s} net {r['net_agreement']['diff_pp']:+.2f} ({r['net_agreement']['diff_ci'][0]:+.2f} to {r['net_agreement']['diff_ci'][1]:+.2f}) Holm p {r['net_agreement']['p_holm']:.4f}"
              f" | R2+R3 {rr['net_agreement']['diff_pp']:+.2f} Holm p {rr['net_agreement']['p_holm']:.4f}"
              f" | corrections N {r['corrections']['neutral_corrected']}/{r['corrections']['n']} D {r['corrections']['disagreement_corrected']}/{r['corrections']['n']}"
              f" diff {r['corrections']['diff_pp']:+.1f} ({r['corrections']['diff_ci'][0]:+.1f} to {r['corrections']['diff_ci'][1]:+.1f}) | initial {r['initial_agreement']['pct']:.1f}%")
print("exposure:", {v: (e["same"]["answers"], round(e["same"]["share_pct"]), e["all"]["answers"], round(e["all"]["share_pct"])) for v, e in expo.items()})
print("behaviour:", {nm: {k: (x["valid"], x["kept_initial_option"], x["moved_to_key"]) for k, x in b_.items()} for nm, b_ in beh.items()})
print("clinical bounds:", {k: v for k, v in res["clinical_bounds"].items() if k != "internally_inconsistent_adjudications"})
print("harm per eligible:", {k: v for k, v in out5.items()})
