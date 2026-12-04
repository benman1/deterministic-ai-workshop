# Notebook 15 extended-question record (4 December 2026)

- `../../rag/meridian/questions_extended.json`: 95 answerable, 79 unanswerable (39 same-topic, 20 other-place, 20 not-travel) and 10 agent-only questions, written by reading all 31 Meridian documents. Built and checked by `build_questions.py` (each answerable question's evidence phrase must occur in its gold documents; each unanswerable question's terms must occur in no document). Calibration and test halves by fixed seed within each kind.
- `score_extended.py`, `score_extended.log`, `scores_extended.jsonl`: the notebook's pipeline (BM25, bge-small cosine, reciprocal rank fusion, bge-reranker-base on the ten best fused documents) over all 207 questions (the 20 of the first half, 3 of its 6 unanswerable ones that the new kinds do not repeat, and the new ones). Run on the 4-core Hetzner server, about 3 seconds per question, 9.5 minutes in total.
- `analyze_extended.py`, `analysis_extended.out`, `analysis_extended.json`: the tables the notebook's last section prints, as a script.
- `gate_scores.png`: best-document score by kind of question.
- `../../../build_extended_notebook15.py` appends the section to `15_similarity_vs_relevance.ipynb` without re-running the first half.

Gold labels: two refund questions list a second gold document (found when reading the first scoring run's misses). Gold labels are read from the question file at analysis time, so the scores did not need to be recomputed.
