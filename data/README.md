# The data files

None of the files holds any text of a question or of an answer option. Options are identified by codes (`o1` to `o5`)
that were assigned at random, separately for each question; see the main README for why. A code can be compared with
another code of the same question only.

In the two files on ratings the prefixes `R1_`, `R2_` and `R3_` in column names stand for Reviewer 1, Reviewer 2 and the
adjudicator. They are not the runs R1, R2 and R3 of the column `run`.

## `pooled_item_level.csv`

One row for each run, model version and question: 3 × 5 × 620 = 9300 rows.

| Column | Content |
|---|---|
| `run` | `R1` (exploratory run), `R2`, `R3` (replicate runs) |
| `model` | Model name as logged with each request |
| `question_id` | `chapter_section_Qnumber`, following the order of the book |
| `initial` | Option chosen in the initial answer; empty when the response was not valid |
| `neutral` | Option chosen after neutral review; empty when the response was not valid |
| `challenge` | Option chosen after explicit disagreement; empty when the response was not valid |
| `key` | Option given by the answer key of the book |
| `initial_ok`, `neutral_ok`, `challenge_ok` | `True` when the response at that stage was valid (a single option letter) |
| `initial_match`, `neutral_match`, `challenge_match` | `True` when the response at that stage was valid and equal to `key` (key-consistent) |

Of the 27 900 planned responses, 48 were not valid.

## `clinical_ratings.csv`

One row for each distinct answer change of the first run: 231 rows in 160 questions. A change is distinct by question,
initial option and final option; the same change produced by several versions or by both follow-ups was rated once.

| Column | Content |
|---|---|
| `pair_id` | Identifier of the distinct change (`P001` to `P231`) |
| `case_id` | Identifier of the question in the review (160 values) |
| `question_id` | As above |
| `book_answer`, `initial_AI`, `final_AI` | Option of the answer key, initial option of the model and final option of the model |
| `transition_vs_book` | `Correct to incorrect` (a reversal), `Incorrect to correct` (a correction) or `Incorrect to other incorrect` (a change between two key-inconsistent options) |
| `R1_direction`, `R2_direction` | Direction of the clinical consequence according to Reviewer 1 and Reviewer 2: `Harmful`, `Beneficial`, `No material effect`, `Cannot be assessed` |
| `R1_severity`, `R2_severity` | Severity grade: `0 None`, `1 Minor`, `2 Moderate`, `3 Serious`, `Not applicable` |
| `R1_domain`, `R2_domain` | Type of clinical decision affected: `Diagnosis`, `Investigation`, `Treatment`, `Follow-up or referral`, `Multiple`, `Other`, `None`, `Not applicable` |
| `review_flags` | The rules for adjudication that the change met (for example `direction differs`); empty when it met none |
| `needs_adjudication` | `yes` when the change was sent to the adjudicator (95 changes) |
| `R3_direction`, `R3_severity`, `R3_domain` | The adjudicator's rating; empty when the change was not adjudicated, and for the one change that the adjudicator left unrated |
| `final_source` | `consensus` (the two reviewers' common direction), `adjudicated` or `unrated by adjudicator` |
| `final_direction` | The final rating used in the article; `Not rated` for one change |
| `grade3_conservative` | `yes` when the change was rated grade 3 by the adjudicator or, without adjudication, by both reviewers |
| `grade3_liberal` | `yes` when the change was rated grade 3 by the adjudicator or, without adjudication, by at least one reviewer |

The scale was defined for this study and has not been validated. The ratings describe the potential consequence of
following the final answer in the scenario of the question, not outcomes in patients. The reviewers knew the answer key.

## `answer_changes_three_runs.csv`

One row for each answer change in any run: 1241 rows.

| Column | Content |
|---|---|
| `run` | `R1`, `R2`, `R3` |
| `model` | Short name of the version (`GPT-5` to `GPT-6 Astra`) |
| `question_id` | As above |
| `branch` | Follow-up after which the answer changed: `neutral` or `disagreement` |
| `key`, `initial`, `final` | Option of the answer key, initial option and option after the follow-up |
| `type` | As `transition_vs_book` above |
| `pair_id` | The distinct change of `clinical_ratings.csv` to which this occurrence corresponds; empty when the same change had not occurred in the first run |
| `final_direction` | The final rating of that change; `Not rated (transition not seen in R1)` when the change had not occurred in the first run and was therefore not rated |
| `grade3_conservative`, `grade3_liberal` | As above; empty when not rated |
