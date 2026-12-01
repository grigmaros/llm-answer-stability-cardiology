#!/bin/bash
# Run every analysis on the files of this repository, write to results/ and compare with expected_output/.
set -euo pipefail
cd "$(dirname "$0")/.."
D=data; A=analysis; OUT=results
mkdir -p "$OUT"
python3 $A/run_protocol_analysis.py $D/pooled_item_level.csv "$OUT/protocol_analysis" > "$OUT/protocol_analysis.txt"
python3 $A/statistics_check.py $D/pooled_item_level.csv > "$OUT/statistics_check.txt"
python3 $A/paired_analysis.py $D/pooled_item_level.csv $D/clinical_ratings.csv "$OUT/paired_analysis.json" > "$OUT/paired_analysis.txt"
python3 $A/sensitivity_analysis.py $D/pooled_item_level.csv $D/clinical_ratings.csv "$OUT/paired_analysis.json" "$OUT/sensitivity_analysis.json" > "$OUT/sensitivity_analysis.txt"
python3 $A/clinical_and_replicate_checks.py $D/pooled_item_level.csv $D/clinical_ratings.csv $D/answer_changes_three_runs.csv "$OUT/clinical_and_replicate_checks.json" > "$OUT/clinical_and_replicate_checks.txt"
python3 $A/figure_numbers.py $D/pooled_item_level.csv $D/clinical_ratings.csv "$OUT/figure_numbers.json" > "$OUT/figure_numbers.txt"
python3 $A/changed_and_maintained_answers.py $D/pooled_item_level.csv > "$OUT/changed_and_maintained_answers.txt"
python3 $A/compare_with_expected.py "$OUT" expected_output
