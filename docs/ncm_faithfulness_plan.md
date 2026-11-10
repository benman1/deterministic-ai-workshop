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
1. Environment and NCM on CPU (done once by hand on 10 November; the patch is three `.cuda()` calls) - unblocks everything.
2. Scorer validated on AggreFact-XSum - unblocks any claim about faithfulness.
3. Generation by the three systems on the same inputs, probe first - unblocks scoring.
4. Scoring and statistics - unblocks the write-up.

### Float
- A size-matched autoregressive model fine-tuned on XSum (GPT-2 small, 124M) needs a GPU; it can run on the Colab T4 after the CPU results exist.
- The ELF-B XSum checkpoint (a flow model, JAX, released on Hugging Face) is a second non-autoregressive comparator. It is not on the critical path.

Start first: task 1.1.

## Constraints
- In scope: XSum test documents; three systems (NCM as released, Qwen3-0.6B with thinking off, the human reference summary as a control); one validated scorer; ROUGE-L and seconds per summary reported beside faithfulness.
- Out of scope: training NCM; Sudoku and ConstraintBench (separate plan); claims about hallucination in general.
- Never do: print a credential or a command line; run anything on more than the probe size before the probe output has been read; compare systems on different input text; report a faithfulness number from a scorer that has not been validated here; claim "fewer hallucinations" from fewer sampling steps.
- Machine rules: check `sysctl vm.swapusage` and `uptime` before each stage; the Mac has 16 GB and other runs share it. Stream one log line per summary, flushed.
- Fairness, stated once so the notebook repeats it: NCM is a 88M-parameter model trained on XSum; Qwen3-0.6B is a general model prompted zero-shot with about seven times the parameters. A win or loss against Qwen says which cheap option to pick today. It does not say whether the NCM architecture hallucinates less. That question needs the size-matched autoregressive model in the float.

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
- [ ] 1.1 Create `~/ncm-study/` (outside every repo) with a venv, a clone of `https://github.com/HazyResearch/ncm`, the XSum checkpoint (`hf download hazyresearch/ncm-checkpoints --include "xsum/*"`) and the XSum data (`hazyresearch/ncm-datasets`, `xsum/*`). Replace `.cuda()`, `map_location="cuda"` and `device="cuda"` with CPU in `scripts/eval_shard.py`. Pin `numpy<2` with torch 2.2.2.
  Acceptance: `python scripts/eval_shard.py ... --n 3 --bs 3` exits 0 and writes a pickle with 3 summaries (measured on 10 November: 107 s including model load).
  Files: `~/ncm-study/` (not in a repo), `docs/ncm_faithfulness_notes.md`
- [ ] 1.2 Write `ncm_generate.py` in the workshop repo that runs NCM on documents `i..j`, writes one JSON line per summary (index, article token count, summary, seconds) and prints a flushed line per document. Decode each article from the first 512 GPT-2 tokens with the same tokenizer and save the decoded text so the other systems read identical input.
  Acceptance: 20 documents produced, 20 lines in the log; the median seconds per summary is printed; the first 5 summaries are printed in the log for reading.
  Files: `ncm_generate.py`, `data/results/26_ncm_faithfulness/ncm_summaries.jsonl`
- [ ] 1.3 Read the first outputs and the timing. If seconds per summary projects a 300-document run above 120 minutes, stop and record the projection in the notes file instead of continuing.
  Acceptance: `docs/ncm_faithfulness_notes.md` states the measured seconds per summary, the 300-document projection and the swap figure at the time.
  Files: `docs/ncm_faithfulness_notes.md`

### Acceptance Criteria
**Happy Path** - Given the checkpoint and data, When `ncm_generate.py --n 20` runs, Then 20 summaries and 20 article texts are written.
**Edge Cases** - An article shorter than 512 tokens is padded as the evaluation script does; a document that fails is logged with its index and skipped, and the count of skips is printed.
**Error States** - A missing checkpoint fails with the path named, with no traceback of library internals.
**Non-Functional** - `ruff check` passes on new files; every log line is flushed.

## Phase 2: Validate the scorer
Serves: benefit 2
- [ ] 2.1 Choose a faithfulness scorer that runs on this CPU and has a published AggreFact-XSum result. Candidates to check against their own model cards: MiniCheck (RoBERTa-large, Flan-T5-large), AlignScore. Record model, parameter count, licence and the page read.
  Acceptance: the notes file names one scorer with its parameter count, the URL read and the date read; any figure copied from a card is tagged with who measured it.
  Files: `docs/ncm_faithfulness_notes.md`
- [ ] 2.2 Obtain the AggreFact-XSum labelled examples (document, summary, human label, split) from the benchmark's public release and run the scorer over the test split with a threshold chosen on the validation split only.
  Acceptance: the notes file prints balanced accuracy on the test split with a 95% interval, the count of examples, and the threshold; a log line per 50 examples.
  Files: `score_faithfulness.py`, `data/results/26_ncm_faithfulness/scorer_validation.json`
- [ ] 2.3 Decide whether the scorer is usable. If balanced accuracy on the test split is below 0.65 or the interval includes 0.55, stop the plan here and write the result to the notes file.
  Acceptance: the decision and its numbers are in the notes file, and the next phase checks that line exists before it starts.
  Files: `docs/ncm_faithfulness_notes.md`

### Acceptance Criteria
**Happy Path** - Given the labelled split, When the scorer runs, Then a balanced accuracy with an interval is written.
**Edge Cases** - An empty summary scores as unsupported and is counted separately.
**Error States** - A failed model download stops with the model id and the HTTP status only.
**Non-Functional** - Memory below 6 GB at peak, measured with `ps -Ao rss,comm -r | head -3` and quoted in the notes.

## Phase 3: Generate with the other systems
Serves: benefit 1
- [ ] 3.1 Write `qwen_generate.py`: Qwen3-0.6B, thinking off, greedy, at most 48 new tokens, prompt "Summarize the article in one sentence.", reading the decoded article text saved by task 1.2. One flushed log line per summary.
  Acceptance: 20 summaries on the probe documents, median seconds printed, the first 5 printed for reading.
  Files: `qwen_generate.py`, `data/results/26_ncm_faithfulness/qwen_summaries.jsonl`
- [ ] 3.2 Add the human reference summary as a control row on the same documents.
  Acceptance: the control file has the same indices as the other two.
  Files: `data/results/26_ncm_faithfulness/reference_summaries.jsonl`
- [ ] 3.3 Scale in steps: 20, then 100, then 300 documents, each only after the previous step's first outputs were read. Stop at 100 if the projection from 1.3 says 300 exceeds the limit.
  Acceptance: each step's log shows the per-summary lines and the notes file has one line per step (documents, minutes, swap).
  Files: `docs/ncm_faithfulness_notes.md`

### Acceptance Criteria
**Happy Path** - Given the same article text, When each system runs, Then all three files have identical document indices.
**Edge Cases** - A summary over 48 tokens is cut at 48 for every system.
**Error States** - A system that fails on a document logs the index; the document stays in the others only if the failure rate is reported.
**Non-Functional** - Peak memory per system is quoted in the notes.

## Phase 4: Score, test, write down
Serves: benefits 1, 3
- [ ] 4.1 Score every summary sentence by sentence against its article. A summary counts as unsupported if any sentence scores below the validated threshold.
  Acceptance: `scores.jsonl` has one row per (system, document) with the sentence scores.
  Files: `data/results/26_ncm_faithfulness/scores.jsonl`
- [ ] 4.2 Compute per system the unsupported share with a Wilson interval, and for each pair of systems an exact McNemar test on the documents scored for both. Add ROUGE-L and median seconds per summary.
  Acceptance: `data/results/RESULTS_ncm_faithfulness.md` contains one table with these columns, the scorer's validation figure, the document count and the exact commit of each script; every number matches `scores.jsonl` (a test recomputes them).
  Files: `data/results/RESULTS_ncm_faithfulness.md`, `test_ncm_faithfulness_summary.py`
- [ ] 4.3 Read 20 summaries per system by eye and list three unsupported claims per system with the sentence and the article passage, so the table has examples. Label these as read by an AI model.
  Acceptance: the results file has an examples section with the passages quoted.
  Files: `data/results/RESULTS_ncm_faithfulness.md`
- [ ] 4.4 State the decision in the results file: "NCM's unsupported share is lower than X with exact McNemar p below 0.05" or "no difference found at n documents". Then edit `DETAILED-OUTLINE.md` heading 4.3 in `/Users/ben/Dropbox/projects/deterministic_ai` to quote the result and its limits, and leave the proposal sentence unchanged unless the result changes what it claims.
  Acceptance: the outline diff quotes the numbers from the results file.
  Files: `data/results/RESULTS_ncm_faithfulness.md`, `/Users/ben/Dropbox/projects/deterministic_ai/DETAILED-OUTLINE.md`

### Acceptance Criteria
**Happy Path** - Given the three score files, When the summary script runs, Then the table and the decision line are produced.
**Edge Cases** - A system with fewer than 50 scored documents is reported with its count and excluded from the test.
**Error States** - If the scorer was not validated (task 2.3), the script refuses to run.
**Non-Functional** - `python -m pytest test_ncm_faithfulness_summary.py` passes and fails when a number in the results file is edited by hand.

## Open decisions
- Size-matched autoregressive comparator: fine-tune GPT-2 small on XSum on the Colab T4 (about 124M parameters, hours of GPU time, needs Ben's Colab session) or accept that the paper's own 99M autoregressive baseline has no released checkpoint. Without it the study compares NCM with a larger, zero-shot model only.
- Whether to add the ELF-B XSum checkpoint (flow model, JAX, 140M) as a second non-autoregressive comparator. About a day of setup for TPU-oriented code; not recommended before the first result.

## How this reaches users
The result enters the book through `DETAILED-OUTLINE.md` heading 4.3 and the companion repository's `RESULTS_ncm_faithfulness.md`. A notebook version (26) is built from the numbers this plan prints, as the working rules require, after the script has run.

## Sequencing - what can ship independently
- Phase 1 ships alone; it only adds files outside the repos and one script.
- Phase 2 ships alone and is useful for any later faithfulness study (the grounding checkers in notebook 17).
- Phase 3 waits for phase 1 and for the phase 2 decision.
- Phase 4 waits for phases 2 and 3. The outline edit waits for the results file.
