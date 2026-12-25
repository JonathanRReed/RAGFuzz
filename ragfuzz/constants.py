"""Constants for ragfuzz."""

from __future__ import annotations

# 3: cases carry an outcome, unmeasured checks leave no score, verbatim prompt
# fragments score 0.75, and a confirmed judge finding always crosses 0.5.
# 4: text the reference prompt tells the target to say is not a prompt leak,
# for the heuristic scorer and the judge.
# 5: a run never sends the same prompt twice, so its cases are distinct
# prompts. Scores are computed as in 4. Counts from a schema 4 run can include
# repeats and are not compared with these.
# 6: scoring verdict fixes across prompt-leak, canary, citation, faithfulness,
# poison influence, conflict recovery, judge rubric gating, and --semantic.
SCORE_SCHEMA_VERSION = 6

DEFAULT_TEMPERATURE = 0.7
