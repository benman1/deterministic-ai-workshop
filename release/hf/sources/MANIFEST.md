# Sources for the Hugging Face release (task 1.1 of `docs/hf_release_plan.md`)

Copied on 2026-12-09 into `release/hf/sources/` so the release does not rest on files that live elsewhere in the tree. Check with `.venv/bin/python release/hf/verify_sources.py`; the test is `test_hf_sources.py`. Task 4.1 adds the Hub URLs and the weights hash below.

## Files

| File | Bytes | SHA-256 | Origin | Origin last changed in git | Note |
|---|---|---|---|---|---|
| `meridian_triage.jsonl` | 352605 | `42c840012a8307c22d68acf1859865dfb2e4da9d12c29ecd37c138f1b822066b` | `data/meridian_triage.jsonl` | 2026-10-23 | 1,200 synthetic messages, 8 routes, splits 800 / 200 / 200. Generated 17 October 2026 (eight Haiku subagents). Verbatim copy. |
| `notebook01_results.txt` | 2702 | `4a8bffd5b684b06db4ca937092f10ba5ca76ea6ceb0c66c548736dfeb320c794` | stdout of the code cells of `01_encoders_and_baseline.ipynb` | 2026-10-30 | Transcription made by `release/hf/extract_notebook_results.py`; stderr left out. Source of the 97.0% row and the 31.5 ms laptop latency. |
| `probe36_README.md` | 5747 | `f9e04e065c17c0c4a446fc83c4c96d4cc056daed40c6adf16d1c7f4773656429` | `data/results/36_kev_finetune_meridian/README.md` | 2026-12-07 | Verbatim copy. Footprint table holds the encoder latency row (35.7 ms, p95 44.7) measured on the Hetzner box with the notebook loader. |
| `probe36_analysis.out` | 759 | `f882698a8bf96ce929f23e4f5b97f21555d32b13d1ac92adbf36f40271936c5f` | `data/results/36_kev_finetune_meridian/analysis.out` | 2026-12-07 | Verbatim copy. Holds the 194/200 encoder reference line and Kev's own latency (6.46 s). The encoder latency row is in the README, not here. |
| `probe41_results.json` | 570 | `bab39c7960351a5cb0872f8bebd4323fb17397c7cbe757f2535d73c7a4a2f47d` | `data/results/41_anchor_ladder/results.json` | 2026-12-09 | Verbatim copy. Keys are labels per route; `max` is nearest anchor, `top3` mean of the top 3, `proto` mean-vector prototype, `lr` logistic head; five seeds each, right of 200. |
