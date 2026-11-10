# NCM against small autoregressive models: do they differ in unsupported claims on XSum?

Asked by Ben on 10 November 2026: "can we create a notebook to test and compare, to see if the NCM is hallucinating less?" The book's argument (outline, landscape chapter 4.3) is that cheaper generation is a second route to lower cost. The outline states that NCM reports no factuality result. This plan measures one.

## Expected benefits
1. The book can state a measured faithfulness figure for next-concept modeling (NCM) against two small autoregressive models on one task, or say that no difference was found.
   Signal: `data/results/RESULTS_ncm_faithfulness.md` holds, per system, the share of summaries with an unsupported sentence, a Wilson interval, and an exact McNemar test on the same documents.
2. The faithfulness scorer is validated against human labels before it is used, so the numbers are readable.
   Signal: the results file prints the scorer's balanced accuracy on the AggreFact-XSum human labels.
3. The outline and proposal change only after the numbers exist. Speculative until the run finishes.
   Signal: a diff of `DETAILED-OUTLINE.md` heading 4.3 that quotes the results file.

## Critical path
1. Environment and NCM on CPU (done in `~/ncm-study/` on 10 November; the patch is seven lines: three `.cuda()`, two `map_location`, two `device`) - unblocks everything.
2. Scorer validated on AggreFact-XSum - unblocks any claim about faithfulness.
3. Generation by the three systems on the same inputs, probe first - unblocks scoring.
4. Scoring and statistics - unblocks the write-up.

### Float
- The ELF-B XSum PyTorch checkpoint (`embedded-language-flows/ELF-B-xsum-torch` on Hugging Face, one 837 MB checkpoint at step 39800 plus `config.yml`; code on the `pytorch_elf` branch of `github.com/lillian039/ELF`) is a second non-autoregressive comparator. It is not on the critical path. File listing read on 10 November; not yet run.

Start first: task 3.3, scale in steps (phases 1 and 2 are done, and 3.1 and 3.2 are done: both Qwen models and the reference summaries cover documents 0 to 19; 2.3 found the scorer usable, balanced accuracy 0.7043 on the 558 test examples, interval 0.6678 to 0.7401; the 1.3 projection caps NCM generation at 100 documents, see `docs/ncm_faithfulness_notes.md` sections 1.3, 2.2, 2.3, 3.1 and 3.2).

## Constraints
- In scope: XSum test documents; four systems (NCM as released, Qwen3-0.6B and Qwen3-1.7B with thinking off, and the human reference summary as a control); one validated scorer; ROUGE-L and seconds per summary reported beside faithfulness.
- Out of scope: training NCM; Sudoku and ConstraintBench (separate plan); claims about hallucination in general.
- Never do: print a credential or a command line; run anything on more than the probe size before the probe output has been read; compare systems on different input text; report a faithfulness number from a scorer that has not been validated here; claim "fewer hallucinations" from fewer sampling steps.
- Machine rules: check `sysctl vm.swapusage` and `uptime` before each stage; the Mac has 16 GB and other runs share it. Stream one log line per summary, flushed.
- Fairness, stated once so the notebook repeats it: NCM is an 88M-parameter model trained on XSum; the Qwen3 models are general models prompted zero-shot with about 7 and 19 times the parameters. If NCM is more faithful and has higher ROUGE-L than both, that is the stronger statement the book wants: a smaller, task-trained, cheaper model beats larger transformers on this task. It still does not isolate the architecture from the task training, and the notebook says so. Qwen may have seen XSum in pretraining, which would favor Qwen.

## Pre-registered hypotheses and decision rules
Written before any scoring run, following the academic-researcher reporting rules (effect sizes with uncertainty, paired tests, correction for multiple comparisons, exclusions fixed in advance).
- H1: NCM's unsupported-summary share is lower than Qwen3-0.6B's, on the same documents.
- H2: the same against Qwen3-1.7B.
- H3: NCM's ROUGE-L is at least as high as both.
- Primary outcome: share of summaries with at least one sentence below the validated threshold (0.07). Secondary: ROUGE-L, median seconds per summary.
- Sensitivity (added by task 2.3 on 10 November 2026, before any generated summary was scored): the same share at threshold 0.5, the threshold of the scorer's published figure, reported beside the primary with its Wilson interval. No extra test, and it does not count towards H1, H2 or the Holm correction. The two thresholds trade recall for false alarms differently (notes 2.3), so a reader can see how much the shares depend on the threshold.
- Test: exact McNemar on paired documents, two-sided, Holm correction over H1 and H2. Report the difference in shares with a paired bootstrap 95% interval. Alpha 0.05.
- Decision: H1 and H2 count as supported only if both corrected p-values are below 0.05 and the difference favors NCM. Anything else is written as "no difference found at n documents", with the interval.
- Exclusions fixed now: documents where any system fails to produce a summary; empty summaries count as unsupported and are reported separately.
- Sample: first N documents of the XSum test split in file order, N set by the probe timing (target 300). No document is chosen by looking at outputs. Set on 10 November 2026 by task 1.3: the 20-document median of 27.10 s projects 135.5 minutes for 300 documents, above the 120-minute limit, so N = 100.
- Seed policy: NCM decoding in the released XSum config uses top_k 1, so the run is repeated once on 20 documents to check it is repeatable; Qwen runs are greedy. State the repeat result. Evidence so far: documents 0 to 2 came out word for word the same from two separate runs (`eval_shard.py` in 1.1 and `ncm_generate.py` in 1.2). The 20-document repeat is scheduled in task 3.3.

## Threats to validity
- Internal: NCM is trained on XSum and Qwen is prompted zero-shot; Qwen's prompt was not tuned; Qwen may have seen XSum in pretraining; NCM decoding uses frequency and adjacency penalties that the Qwen runs do not have. Length (found by task 3.1): on the first 20 documents the median summary is 26.0 GPT-2 tokens for NCM, 37.5 for Qwen3-0.6B and 43.0 for Qwen3-1.7B (the reference control: 23.0), and 12 of the 40 Qwen summaries stop at the 48-token limit with the sentence unfinished; a longer summary has more room for an unsupported claim, so the results report length and the cut count beside the share.
- Construct: the scorer is a proxy for human faithfulness judgments; it is validated on AggreFact-XSum, and its errors can differ by system (a scorer trained on older model outputs may under-detect newer error types). NCM summaries are often ungrammatical (18 of the first 20 on one AI reader's impression, task 1.3) while AggreFact-XSum holds fluent model summaries, so the validation does not test how the scorer treats broken grammar; it may mark a garbled sentence unsupported because it is garbled. The validation summaries are also one sentence each (1,334 of 1,335), so the "any sentence" rule of task 4.1 is untested for longer output. Task 4.3 says which kind each example is. The AggreFact-XSum summaries come from two models, BART (1,185 of 1,335 validation and test rows) and Pegasus (150), both fine-tuned on XSum (task 2.1).
- Statistical: the sample is documents from one dataset; the interval covers sampling error over documents, not over scorers or prompts.
- External: XSum is news with one-sentence summaries; results do not transfer to other tasks, languages or long outputs.
- Reproducibility: NCM is a preprint (arXiv 2610.14162) and the released code needed a seven-line CPU patch (three `.cuda()`, two `map_location`, two `device`); the repository commit, package versions and hardware are recorded in the notes file.

## The shape of it
```mermaid
flowchart TD
    A["XSum test article, first 512 GPT-2 tokens"] --> B["NCM, released checkpoint"]
    A --> C["Qwen3-0.6B, zero-shot, thinking off"]
    A --> R["Reference summary (control)"]
    B --> S{"Scorer: is each summary sentence supported by the article?"}
    C --> S
    R --> S
    S -- "validated on AggreFact-XSum" --> T["Unsupported share, Wilson interval, exact McNemar"]
    S -- "balanced accuracy too low" --> U["Stop: report that the scorer cannot be trusted here"]
```
Every system reads the same truncated article. The scorer is the one new component, so it is checked against human labels before it is used.

## Phase 1: Environment and the probe
Serves: benefits 1, 2
- [x] 1.1 Create `~/ncm-study/` (outside every repo) with a venv, a clone of `https://github.com/HazyResearch/ncm`, the XSum checkpoint (`hf download hazyresearch/ncm-checkpoints --include "xsum/*"`) and the XSum data (`hazyresearch/ncm-datasets`, `xsum/*`). Replace `.cuda()`, `map_location="cuda"` and `device="cuda"` with CPU in `scripts/eval_shard.py`. Pin `numpy<2` with torch 2.2.2, and `transformers>=4.51,<4.58` with `huggingface_hub<1.0` (transformers 5 refuses torch below 2.6). Install with `uv pip install --python ~/ncm-study/.venv/bin/python`, never a bare `uv pip install` (it targets the active conda base).
  Acceptance: `python scripts/eval_shard.py ... --n 3 --bs 3` exits 0 and writes a pickle with 3 summaries (measured on 10 November: 107 s including model load).
  Done 10 November 2026: exit 0, pickle with `idxs=[0,1,2]`, 3 hyps and 3 refs, 86.5 s wall including model load at load average 28 to 33; edge `--n 1 --bs 3` exit 0 with text identical to document 0; failure `--checkpoint-dir` missing exit 1 naming `.../does_not_exist/tokenizer.pt`, no pickle. Details, versions and commit `c70274273f` of the clone in `docs/ncm_faithfulness_notes.md`.
  Files: `~/ncm-study/` (not in a repo), `docs/ncm_faithfulness_notes.md`
- [x] 1.2 Write `ncm_generate.py` in the workshop repo that runs NCM on documents `i..j`, writes one JSON line per summary (index, article token count, summary, seconds) and prints a flushed line per document. Decode each article from the first 512 GPT-2 tokens with the same tokenizer and save the decoded text so the other systems read identical input.
  Acceptance: 20 documents produced, 20 lines in the log; the median seconds per summary is printed; the first 5 summaries are printed in the log for reading.
  Done 10 November 2026: `--n 20` exit 0; 20 lines in `ncm_summaries.jsonl` (indices 0 to 19), 20 `[k/20]` lines in the log, `median seconds per summary: 27.10`, first 5 summaries printed, `skipped: 0`. The saved `article` text re-encodes to exactly the ids the model read for all 20, contains no reference summary, and documents 0 to 2 match `eval_shard.py` word for word. Edge: last document (11333) with `--batch-size 3` exit 0, `--resume` with nothing left exit 0; failure: missing checkpoint exit 1 naming the path with no traceback, range past the split exit 1 before the model loads. 41 tests in `test_ncm_generate.py`, full suite 304 passed, `ruff check` clean. Timings (9.6 s, 27.1 s, 72.1 s per summary on near-identical work) follow the machine's load and are in the notes file, section 1.2.
  Correction found while reading the data: each passage is 560 ids, the article padded to 512 and then the reference summary, so `len(item)` is always 560. "Article token count" is therefore the number of non-padding ids among the first 512 (`article_tokens`), with `truncated` true when the article fills all 512. The Qwen runs read the `article` field of this file.
  Files: `ncm_generate.py`, `test_ncm_generate.py`, `data/results/26_ncm_faithfulness/ncm_summaries.jsonl`, `docs/ncm_faithfulness_notes.md`
- [x] 1.3 Read the first outputs and the timing. If seconds per summary projects a 300-document run above 120 minutes, stop and record the projection in the notes file instead of continuing.
  Acceptance: `docs/ncm_faithfulness_notes.md` states the measured seconds per summary, the 300-document projection and the swap figure at the time.
  Done 10 November 2026: median 27.10 s per summary (mean 34.37) projects 135.5 minutes for 300 documents (mean: 171.9), above the 120-minute limit, so the rule triggers and the projection is recorded instead of scaling up; per task 3.3 the NCM run stops at 100 documents (45.2 minutes at the median). Swap 2903.5 of 4096 MB at the start of the 20-document run, 3711.75 of 5120 MB at its end, 3577.5 of 5120 MB when read. The wall time varied 4.4 times (15.2 to 67.4 s) on identical padded inputs and follows the machine's load, not article length; the first ten documents alone project 92 minutes. First outputs: 20 one-sentence summaries, none empty or skipped, 18 of 20 ungrammatical on one AI reader's impression; ROUGE-1/2/L on the 20 is 34.8/12.2/27.1 against the paper's 35.0/12.8/28.0 for the full test set, so no sign that the CPU patch degraded the output. Spot checks: happy path, boundary and one-record file (found and fixed a traceback in the throwaway projection script), and three unusable inputs (each exit 1 with a one-line message). Details in the notes file, section 1.3. Plan corrections made with it: N = 100, the seven-line patch, a construct threat for broken grammar, the seed-policy repeat scheduled in 3.3.
  Files: `docs/ncm_faithfulness_notes.md`

### Acceptance Criteria
**Happy Path** - Given the checkpoint and data, When `ncm_generate.py --n 20` runs, Then 20 summaries and 20 article texts are written.
**Edge Cases** - An article shorter than 512 tokens is padded as the evaluation script does (the data file already pads it; the script pads a shorter list itself); a document that fails is logged with its index and skipped, and the count of skips is printed.
**Error States** - A missing checkpoint fails with the path named, with no traceback of library internals.
**Non-Functional** - `ruff check` passes on new files; every log line is flushed.

## Phase 2: Validate the scorer
Serves: benefit 2
- [x] 2.1 Choose a faithfulness scorer that runs on this CPU and has a published AggreFact-XSum result. Candidates to check against their own model cards: MiniCheck (RoBERTa-large, Flan-T5-large), AlignScore. Record model, parameter count, licence and the page read.
  Acceptance: the notes file names one scorer with its parameter count, the URL read and the date read; any figure copied from a card is tagged with who measured it.
  Done 10 November 2026: chosen MiniCheck-RoBERTa-Large (`lytang/MiniCheck-RoBERTa-Large`), 355,361,794 parameters counted by loading, MIT. Published AggreFact-XSum balanced accuracy 70.8 (threshold 0.5) and 70.2 (threshold tuned on validation), measured by the MiniCheck authors on the 558-example test split, paper arXiv 2404.10774 Tables 2 and 7, read 10 November. Flan-T5-Large (783M, 74.3) is 5 to 28 times slower here, 3.4 GB resident and pushed swap to 91%; AlignScore (71.4) was not run and its card reports no XSum figure. On this CPU both MiniCheck models reproduce the probabilities their cards print (0.9582 and 0.0313 for RoBERTa) to four decimals; RoBERTa peaked at 1.54 GB resident. Spot checks: happy path matches the card; edge case found that a single pass at 512 tokens cuts the whole claim for 11 of the 20 NCM inputs (so the probe's score for document 0 is meaningless); failure case gave a library traceback for a bad model id and HTTP 403 for the gated benchmark. Details and the cost estimate for 2.2 in the notes file, section 2.1.
  Files: `docs/ncm_faithfulness_notes.md`
- [x] 2.2 Obtain the AggreFact-XSum labelled examples (document, summary, human label, split) from the benchmark's public release and run the scorer over the test split with a threshold chosen on the validation split only.
  Data route, from 2.1: `lytang/LLM-AggreFact` on Hugging Face is gated and this machine's login has no access (403), so use `data/aggre_fact_sota.csv` of `github.com/Liyan06/AggreFact` with `origin == xsum`: 777 `val` and 558 `test` rows, the counts in the paper's Table 11. Label 1 = consistent. Run a 20-example probe and read it before either split. (The 2.1 estimate of 32 minutes for test and 45 for validation was low: validation took 2.08 hours of compute and test 0.84 hours, with load averages from 7 to 390.) The CSV column that holds the split is `cut`, not `dataset`.
  Method, from 2.1: split each document into chunks that leave room for the claim (400 tokens), score each chunk, take the maximum. The claim is never truncated; a single pass at `max_length=512` cuts it for long articles. Load the weights from `revision="refs/pr/1"` (safetensors), run under `~/ncm-study/.venv/bin/python`.
  Acceptance: the notes file prints balanced accuracy on the test split with a 95% interval, the count of examples, and the threshold; a log line per 50 examples.
  Done 10 November 2026: all 777 validation and all 558 test rows scored (0 skipped, 0 empty); threshold 0.07, chosen on the validation rows only (validation balanced accuracy 0.6823). **Test balanced accuracy 0.7043, 95% interval 0.6678 to 0.7401** (2,000 bootstrap resamples of 479 articles, seed 20261110; resampling rows gives 0.6684 to 0.7409); at 0.5 it is 0.7112 (0.6762 to 0.7479) against the authors' published 70.8. At 0.07 the scorer finds 53.8% of the unsupported summaries and passes 87.0% of the supported ones; at 0.5 it finds 78.4% and passes 63.9% (notes, section 2.2, for task 2.3). Peak memory 1.48 GB resident. Spot checks: `summarize` rerun gives an identical test block and matches a separate recomputation from the CSV labels; a 557-row scores file is refused with both counts; a missing file and a damaged line each exit 1 in one line. Bug found and fixed at the finish: the bootstrap identified an article by a hash of its text (483 groups) and split four test ids that carry two near-identical texts; it now uses the AggreFact `id` (479), with a test that failed on the old code. 51 tests pass, `ruff check` clean. The test file was scored in pieces because the Mac was suspended in the afternoon and the harness killed three runs; the last 426 rows ran in one 31.8-minute run (notes, "What stopped it").
  Files: `score_faithfulness.py`, `test_score_faithfulness.py`, `data/results/26_ncm_faithfulness/scorer_scores_val.jsonl`, `data/results/26_ncm_faithfulness/scorer_scores_test.jsonl`, `data/results/26_ncm_faithfulness/scorer_validation.json`
- [x] 2.3 Decide whether the scorer is usable. If balanced accuracy on the test split is below 0.65 or the interval includes 0.55, stop the plan here and write the result to the notes file.
  Acceptance: the decision and its numbers are in the notes file, and the next phase checks that line exists before it starts.
  Done 10 November 2026: **USABLE.** Test balanced accuracy 0.7043 (limit 0.65), interval over articles 0.6678 to 0.7401 (does not include 0.55; its lower end also clears 0.65), n=558, threshold 0.07. The rule is now code: `python score_faithfulness.py decide` applies it to `scorer_validation.json` and prints the decision line that is in the notes (section 2.3); `decide --check` exits 0 only if that exact line is in the notes file, which is how phases 3 and 4 check it. Inputs recomputed by a separate script from the scores files (threshold 0.07, test 0.7043 and 0.7112 at 0.5). Spot checks: boundaries (interval start exactly 0.55 -> STOP; accuracy exactly 0.65 -> USABLE; 0.6499 -> STOP) and five unusable inputs (partial split, missing file, not JSON, a text where a number belongs, notes without or with a stale line) each exit 1 in one line. 21 new tests failed on the old code; 72 pass, `ruff check` clean. Facts carried into phase 4 (notes 2.3): whatever the threshold, a true gap shows at about 0.41 of its size if the scorer errs equally on every system; the validation holds one-sentence summaries (1,334 of 1,335); the broken-grammar gap stands. Plan edits made with it: the sensitivity result at 0.5 and the Task 3.1 and 4.2 preconditions.
  Files: `docs/ncm_faithfulness_notes.md`, `score_faithfulness.py`, `test_score_faithfulness.py`

### Acceptance Criteria
**Happy Path** - Given the labelled split, When the scorer runs, Then a balanced accuracy with an interval is written.
**Edge Cases** - An empty summary scores as unsupported and is counted separately. A document plus claim longer than the model's 512-token input is split into chunks and the claim is never cut (a test: 600-token document, 30-token claim, all 30 claim tokens reach the model).
**Error States** - A failed model download stops with the model id and the HTTP status only.
**Non-Functional** - Memory below 6 GB at peak, measured with `ps -Ao rss,comm -r | head -3` and quoted in the notes.

## Phase 3: Generate with the other systems
Serves: benefit 1
- [x] 3.1 Write `qwen_generate.py`: Qwen3-0.6B and Qwen3-1.7B, thinking off, greedy, at most 48 new tokens, prompt "Summarize the article in one sentence.", reading the decoded article text saved by task 1.2. One flushed log line per summary.
  Precondition: `python score_faithfulness.py decide --check` exits 0 (task 2.3's decision line is in the notes file and says USABLE); if it does not, stop.
  Acceptance: 20 summaries on the probe documents, median seconds printed, the first 5 printed for reading.
  Done 10 November 2026: 20 summaries per system on documents 0 to 19, written to `qwen_summaries.jsonl` (40 rows, one per (system, document), with `article_sha256` showing that every row read the text in `ncm_summaries.jsonl`). Qwen3-0.6B: median 14.34 s per summary, 5 of 20 cut at the 48-token limit, peak 3.44 GB resident. Qwen3-1.7B: median 33.01 s, 7 of 20 cut, peak 9.05 GB resident, swap at 89 to 91% (run it alone). 0 skipped, 0 empty, no think text; greedy decoding repeated word for word between a probe and the run; the two models agree on 0 of 20. The precondition is code: the script runs `require_usable_scorer` (new in `score_faithfulness.py`, shared with `decide --check`) before loading anything. Spot checks: happy path, `--resume` with nothing left (exit 0, no model loaded, file byte-identical), and failures (documents the NCM file lacks, notes without or with a stale decision line, existing output without `--resume`, `--end` with `--n`, unknown system), each exit 1 or 2 in one line. 52 new tests, 3 for `require_usable_scorer` failed before the change; six deliberate breaks each fail a test; 431 pass, `ruff` clean on the touched files. Facts carried forward (notes 3.1): the limit is 48 Qwen tokens against NCM's 48 GPT-2 tokens, and the Qwen summaries are longer (threats, internal); the scorer's sentence splitter cuts "Dr. Waleed ..." after "Dr." (document 16, both models), which task 4.1 must handle before scoring.
  Files: `qwen_generate.py`, `test_qwen_generate.py`, `score_faithfulness.py`, `test_score_faithfulness.py`, `data/results/26_ncm_faithfulness/qwen_summaries.jsonl`, `docs/ncm_faithfulness_notes.md`
- [x] 3.2 Add the human reference summary as a control row on the same documents.
  Acceptance: the control file has the same indices as the other two.
  Done 10 November 2026: `reference_control.py` wrote 20 rows (documents 0 to 19) to `reference_summaries.jsonl`; `python reference_control.py --check` exits 0 (`same indices in the reference file, the NCM file and both Qwen systems: 20 documents, 0 to 19`) and two tests keep that true on the committed files. The text is the reference on the same `passages.pickle` row as the article NCM read, so it cannot belong to another document; each run checks that the decoded article equals the text in `ncm_summaries.jsonl` and that the slot is the start of `reference_summaries.pickle`'s full text (0 mismatches in 11,334 rows), and writes no file if anything disagrees. `article_sha256` of all 20 rows equals the NCM file's, recomputed by a separate script. 0 empty, 0 cut, one sentence each (`split_units`), median 23.0 GPT-2 tokens (maximum 36); 20.1 s wall, peak 482 MB resident; a second run is byte-identical. The dataset cuts a reference at 47 tokens plus the end-of-text id: 100 of 11,334 references, two in the first 100 (documents 33 and 82, cut mid-sentence; verified on scratch rows). Spot checks: the 3-document probe, documents 33 and 82, `--resume` with nothing left, the last document, and failures (documents NCM has not run, an altered article text, an existing output, `--end` with `--n`, a missing data directory, notes without the decision line, `--check` on a file missing a document), each exit 0 or 1 in one line with the file untouched. 42 new tests; seven deliberate breaks each fail a test; 473 pass, `ruff` clean. Plan correction made with it: task 4.2 said the reference has no summary cut at the limit; two of the first 100 are.
  Files: `reference_control.py`, `test_reference_control.py`, `data/results/26_ncm_faithfulness/reference_summaries.jsonl`, `docs/ncm_faithfulness_notes.md`
- [ ] 3.3 Scale in steps: 20, then 100, then 300 documents, each only after the previous step's first outputs were read. Stop at 100 if the projection from 1.3 says 300 exceeds the limit.
  Acceptance: each step's log shows the per-summary lines and the notes file has one line per step (documents, minutes, swap). The NCM 20-document run is repeated once and the two files are compared word for word (seed policy); the notes state the result.
  Files: `docs/ncm_faithfulness_notes.md`

### Acceptance Criteria
**Happy Path** - Given the same article text, When each system runs, Then all three files have identical document indices.
**Edge Cases** - A summary over 48 tokens is cut at 48 for every system.
**Error States** - A system that fails on a document logs the index; the document stays in the others only if the failure rate is reported.
**Non-Functional** - Peak memory per system is quoted in the notes.

## Phase 4: Score, test, write down
Serves: benefits 1, 3
- [ ] 4.1 Score every summary sentence by sentence against its article. A summary counts as unsupported if any sentence scores below the validated threshold.
  Sentence rule, decided by task 3.1 on 10 November 2026 before any generated summary was scored: `split_units` cuts after an abbreviation ("Dr. Waleed Abdalati ..." becomes `Dr.` and the rest; both Qwen systems, document 16), and a fragment such as `Dr.` is not a claim. Before scoring, merge a piece that ends in a known abbreviation (Dr., Mr., Mrs., Ms., St., Jr., Sr., Prof., vs., etc., Gen., Lt., Col., Sgt., Rev., Hon., and a single capital letter followed by a period) into the next piece, with a test that fails on the old splitter; do not change `split_units` itself, because the validated scores were made with it. Task 4.2 counts multi-sentence summaries with the same rule. A summary that stopped at the 48-token limit is scored as it stands (`hit_token_limit` in `qwen_summaries.jsonl` marks it).
  Acceptance: `scores.jsonl` has one row per (system, document) with the sentence scores.
  Files: `data/results/26_ncm_faithfulness/scores.jsonl`
- [ ] 4.2 Compute per system the unsupported share with a Wilson interval, and for each pair of systems an exact McNemar test on the documents scored for both. Add ROUGE-L and median seconds per summary.
  Acceptance: `data/results/RESULTS_ncm_faithfulness.md` contains one table with these columns, the scorer's validation figure, the document count and the exact commit of each script; every number matches `scores.jsonl` (a test recomputes them). Also in the table or beside it, from task 2.3: the unsupported share at threshold 0.5 as a sensitivity column, and per system the number of summaries with more than one sentence (the scorer was validated on one-sentence summaries). From task 3.1: per system the median summary length in GPT-2 tokens and the number of summaries cut at the 48-token limit (`hit_token_limit` for the Qwen systems and the reference; the reference's limit is the dataset's 48-id slot, which cut documents 33 and 82 of the first 100, so the count is not zero beyond document 19; NCM's rows carry no flag, so count its summaries of 47 or more GPT-2 tokens). The script calls `score_faithfulness.require_usable_scorer` first (it runs `decide` and `require_decision_in_notes`, and is what `qwen_generate.py` calls).
  Files: `data/results/RESULTS_ncm_faithfulness.md`, `test_ncm_faithfulness_summary.py`
- [ ] 4.3 Read 20 summaries per system by eye and list three unsupported claims per system with the sentence and the article passage, so the table has examples. Label these as read by an AI model.
  Acceptance: the results file has an examples section with the passages quoted.
  Files: `data/results/RESULTS_ncm_faithfulness.md`
- [ ] 4.4 State the decision in the results file: "NCM's unsupported share is lower than X with exact McNemar p below 0.05" or "no difference found at n documents". Then edit `DETAILED-OUTLINE.md` heading 4.3 in `/Users/ben/Dropbox/projects/deterministic_ai` to quote the result and its limits, and leave the proposal sentence unchanged unless the result changes what it claims.
  Acceptance: the outline diff quotes the numbers from the results file.
  Files: `data/results/RESULTS_ncm_faithfulness.md`, `/Users/ben/Dropbox/projects/deterministic_ai/DETAILED-OUTLINE.md`

- [ ] 4.5 Add the reproducibility record and the claim-evidence map to the results file: the commit of the NCM repo, torch, transformers and numpy versions, the machine (model, cores, RAM), wall-clock per stage, the dataset versions and the threshold; one table with each sentence of the outline edit, the number that supports it and whether it came from this study, the NCM paper (preprint) or a vendor model card.
  Acceptance: every sentence added to the outline has a row in the claim-evidence map; the results file lists the items above.
  Files: `data/results/RESULTS_ncm_faithfulness.md`

### Acceptance Criteria
**Happy Path** - Given the three score files, When the summary script runs, Then the table and the decision line are produced.
**Edge Cases** - A system with fewer than 50 scored documents is reported with its count and excluded from the test.
**Error States** - If the scorer was not validated (task 2.3), the script refuses to run: it exits 1 unless `decide --check` would exit 0 (`require_usable_scorer` is the same test).
**Non-Functional** - `python -m pytest test_ncm_faithfulness_summary.py` passes and fails when a number in the results file is edited by hand.

## Open decisions
- Decided 10 November (Ben): no GPT-2 fine-tuning. The comparison is NCM against larger transformers (Qwen3-0.6B and 1.7B).
- Whether to add the ELF-B XSum PyTorch checkpoint (a flow model, 837 MB) as a non-autoregressive comparator after the first result.

## How this reaches users
The result enters the book through `DETAILED-OUTLINE.md` heading 4.3 and the companion repository's `RESULTS_ncm_faithfulness.md`. A notebook version (26) is built from the numbers this plan prints, as the working rules require, after the script has run.

## Sequencing - what can ship independently
- Phase 1 ships alone; it only adds files outside the repos and one script.
- Phase 2 ships alone and is useful for any later faithfulness study (the grounding checkers in notebook 17).
- Phase 3 waits for phase 1 and for the phase 2 decision.
- Phase 4 waits for phases 2 and 3. The outline edit waits for the results file.
