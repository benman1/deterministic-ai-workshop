# NCM faithfulness study: notes

Working notes for `docs/ncm_faithfulness_plan.md`. One section per task, newest last. Numbers carry the date and the load they were measured under.

## 1.1 Environment and NCM on CPU (10 November 2026)

Everything lives in `~/ncm-study/`, outside every repo.

| Item | Value |
|---|---|
| NCM source | `https://github.com/HazyResearch/ncm`, shallow clone, commit `c70274273f489abc73832b2b98584a8483b6b203` (14 October 2026) |
| Python | 3.11.9 (venv `~/ncm-study/.venv`, built from the Anaconda 3.11 interpreter) |
| Pins that matter | `torch==2.2.2` (last wheel for this Intel Mac, `x86_64`), `numpy==1.26.4`, `transformers==4.55.4`, `huggingface-hub==0.36.2`, `tokenizers==0.21.4` |
| Checkpoint | `hazyresearch/ncm-checkpoints`, `xsum/*` into `~/ncm-study/artifacts/xsum` (generator 354 MB, tokenizer 300 MB; `config.yaml` is identical to `config/eval/xsum.yaml`) |
| Data | `hazyresearch/ncm-datasets`, `xsum/*` into `~/ncm-study/data/xsum` (`passages.pickle` 18.5 MB, `reference_summaries.pickle` 1.5 MB) |
| Disk | venv 831 MB, artifacts 640 MB, data 19 MB |
| Model size printed by the script | VQ-VAE tokenizer 60.63M parameters, generator 88.02M parameters |

### Two pins the plan did not have

* `transformers` must stay below 4.58. The unpinned install pulls 5.22, which prints "Disabling PyTorch because PyTorch >= 2.6 is required but found 2.2.2" and then cannot load any model. NCM's own requirement is `transformers>=4.51`; 4.55.4 satisfies it.
* `huggingface_hub` must stay below 1.0 to match. The `hf` command ships in 0.36.2 as before.

### The CPU patch is seven lines, not three `.cuda()` calls

`scripts/eval_shard.py` in the clone has three `.cuda()` calls (lines 50, 51, 156), two `map_location="cuda"` (lines 62, 66) and two `device="cuda"` (lines 157, 166). All seven became CPU with one `sed`:

```
sed -i '' -e 's/\.cuda()/.cpu()/g' -e 's/map_location="cuda"/map_location="cpu"/g' -e 's/device="cuda"/device="cpu"/g' scripts/eval_shard.py
```

`evaluate.py` and `scripts/eval_merge.py` also mention CUDA. Neither is used here: `ncm_generate.py` (task 1.2) will call the generation code directly, and ROUGE-L is computed by the study's own scripts.

The patched file stays inside `~/ncm-study/ncm`, a clone nobody pushes from.

### Setup trap: `uv pip install` ignores `.venv` when conda is active

With `CONDA_PREFIX` set, `uv pip install` without `--python` installs into the **conda base environment**, not into `./.venv`. This happened once during setup: five packages in `/Users/ben/anaconda3` were changed (`transformers` 4.57.6 to 4.55.4, `tokenizers` 0.22.2 to 0.21.4, `filelock` 3.13.1 to 4.2.10, `requests` 2.32.3 to 2.34.2, `urllib3` 1.26.19 to 2.8.0). They were put back to the original versions straight away with `uv pip install --python /Users/ben/anaconda3/bin/python filelock==3.13.1 requests==2.32.3 urllib3==1.26.19 transformers==4.57.6 tokenizers==0.22.2`. The original versions were read from `uv`'s own output and from `conda-meta`; `urllib3` 1.26.19 is the right one because `botocore` and `autopack-tools` in that environment require `urllib3<2`. A final `import transformers, tokenizers, requests, urllib3, filelock` in the base interpreter printed 4.57.6, 0.22.2, 2.32.3, 1.26.19.
Rule for every later install in this study: `uv pip install --python ~/ncm-study/.venv/bin/python ...`, never a bare `uv pip install`.

### Acceptance check (task 1.1)

Measured on 10 November 2026 at 13:23 to 13:27, with load average 28 to 33 on 4 cores and swap 67% to 77% of 4 GB (other runs share the machine, so wall times are pessimistic).

| Check | Input | Expected | Actual |
|---|---|---|---|
| Happy path | `eval_shard.py --config config/eval/xsum.yaml --checkpoint-dir ../artifacts/xsum --data-dir ../data/xsum --n 3 --bs 3 --out ../out/probe3.pkl` | exit 0, pickle with 3 summaries | exit 0; `idxs=[0,1,2]`, 3 hyps, 3 refs; 86.5 s wall including model load; max resident set 1.74 GB, peak footprint 1.60 GB |
| Edge case | same with `--n 1 --bs 3` (batch size larger than the number of documents) | exit 0, pickle with 1 summary, same text as document 0 above | exit 0; `idxs=[0]`, 1 hyp, text identical to document 0 of the 3-document run (greedy decoding is deterministic); 56.9 s wall |
| Failure case | same with `--checkpoint-dir ../artifacts/does_not_exist` | non-zero exit, no output file, path named | exit 1; `FileNotFoundError: ... '../artifacts/does_not_exist/tokenizer.pt'`; no pickle written. The message is a raw traceback; wrapping it into a one-line error is task 1.2's job |

The three summaries (generated, then the human reference):

| Doc | NCM | Reference |
|---|---|---|
| 0 | The number of beds made available for homeless people living in accommodation in Wales has risen in last year, a Welsh housing homelessness charity has said. | There is a "chronic" need for more housing for prison leavers in Wales, according to a charity. |
| 1 | A man has been arrested in connection with a number of firearms ammunition and ammunition were seized in Edinburgh. | A man has appeared in court after firearms, ammunition and cash were seized by police in Edinburgh. |
| 2 | Four people have been charged with, kidnapping, beating, beat and beat a white black man in Chicago. | Four people accused of kidnapping and torturing a mentally disabled man in a "racially motivated" attack streamed on Facebook have been denied bail. |

Read as a first impression only, from three documents: document 0 states a risen number of beds that the reference does not mention, and document 2 repeats "beat" and says "a white black man". Whether such claims are unsupported by the article is what phases 2 to 4 measure.

Rough timing, not a measurement for task 1.3: the 29.6 s difference between the 3-document and the 1-document run suggests about 15 s per extra summary at batch size 3 under load 30. Task 1.2 times this properly.

## 1.2 `ncm_generate.py` (10 November 2026)

`ncm_generate.py` runs the released XSum checkpoint on documents `--start` to `--end` (or `--n` from `--start`) and writes one JSON line per summary to `data/results/26_ncm_faithfulness/ncm_summaries.jsonl`. It must run under `~/ncm-study/.venv/bin/python`; the module imports only the standard library, so `test_ncm_generate.py` (41 tests, fake model) runs under the workshop interpreter. The generation code is a copy of the document-conditional path of `scripts/eval_shard.py` (greedy, top-k 1, frequency penalty 2.0, adjacency penalty 5,4,0.5, all read from `config/eval/xsum.yaml`); it does not import the patched script, because that script runs at import time.

### What the data file holds (the plan's wording was not exact)

Each passage in `passages.pickle` is 560 GPT-2 token ids, already padded. Ids 0 to 511 are the article followed by `<|pad|>` (50257); ids 512 to 559 are the human reference summary, `<|endoftext|>` (50256) and padding. Checked on the first 300 documents: every list has length 560, the padding inside the first 512 is always one trailing run, the tail decodes to the entry in `reference_summaries.pickle` (documents 0, 1, 2), and 111 of 300 articles have no padding in the first 512 ids, so the article was cut at 512 or is exactly 512 long. So `len(item)` is always 560 and says nothing about the article. The record therefore holds:

| Field | Meaning |
|---|---|
| `article_tokens` | non-padding ids among the first 512; at most 512 |
| `truncated` | true when those 512 ids hold no padding (the article may have been cut; its full length is not in the file) |
| `article` | those ids decoded; this is the text the Qwen runs (task 3.1) must read. It never contains the reference summary |
| `summary`, `seconds`, `batch_size`, `index` | as in the plan; `seconds` is the model call divided by the documents in it, and `--batch-size` defaults to 1, so it is per document |

### Acceptance check (task 1.2)

Measured on 10 November 2026, 13:34 to 13:48. Log of the 20-document run: `~/ncm-study/out/ncm_generate_20.log` (outside the repo).

| Check | Input | Expected | Actual |
|---|---|---|---|
| Happy path | `ncm_generate.py --n 20` | 20 JSON lines with article text, 20 `[k/20]` log lines, median printed, first 5 summaries printed | exit 0; 20 lines in the file with indices 0 to 19; 20 `[k/20]` lines in the log; `median seconds per summary: 27.10`; first 5 summaries printed; `skipped: 0`. Separate checks on the file: all 20 saved article texts re-encode with the GPT-2 tokenizer to exactly the non-padding ids the model read; no reference summary appears in any article text; `article_tokens` and `truncated` agree with the data; documents 0, 1, 2 are word-for-word the summaries `eval_shard.py` wrote in task 1.1 (`probe3.pkl`) |
| Edge: shortest article (60 tokens, document 1) | inside the 20-document run | `article_tokens` 60, `truncated` false, padded to 512 | as expected; 10 of the 20 articles are shorter than 512 tokens (60, 325, 64, 499, 250, 140, 301, 76, 265, 401) and 10 are cut or exactly 512 |
| Edge: last document, batch larger than the work | `--start 11333 --n 1 --batch-size 3` | exit 0, one record, index 11333 | exit 0; one record, `article_tokens` 72, `batch_size` 1 (the batch held one document); 72.1 s at load average 36 to 51 |
| Edge: nothing left to do | same with `--resume` on that file | exit 0, no new line, file unchanged | exit 0; `already done: 1; to do: 0`; file still 1 line |
| Failure: missing checkpoint | `--checkpoint-dir ~/ncm-study/artifacts/does_not_exist` | non-zero exit, path named, no library traceback, no output file | exit 1; `error: checkpoint directory not found: /Users/ben/ncm-study/artifacts/does_not_exist (set --checkpoint-dir)`; no file written |
| Failure: range past the end | `--start 11333 --n 2` | non-zero exit, clear message, no output file, rejected before the model loads | exit 1; `error: the range 11333..11335 needs 11335 documents but the split has only 11334 documents`; 9.8 s; no file written |

Other failure paths covered by tests with no model: existing output without `--resume` (refused, file untouched), a damaged line under `--resume` (names the line), missing NCM directory, config or data directory (each named), missing torch (says to use `~/ncm-study/.venv/bin/python`), a document that raises (logged `SKIP doc <index>: ...`, others kept, count printed), a batch that raises (each document retried alone), a model that returns the wrong number of summaries. Breaking the flush, or the one-by-one retry, makes the matching tests fail.

### Raw timing, for task 1.3 (not the projection)

| Run | Documents | Seconds per summary | Machine at the time |
|---|---|---|---|
| Probe | 1 (document 0) | 9.6 (21 s wall including model load) | load average 15.5, 21.7, 21.0; swap 2.7 of 4.1 GB |
| 20 documents | 20 | median 27.1, mean 34.4, min 15.2, max 67.4; first ten median 18.4, last ten median 52.7 | load average 12.8 at the start, 36.0 at the end; swap 2.9 of 4.1 GB at the start, 3.7 of 5.1 GB at the end |
| Last document | 1 (document 11333) | 72.1 | load average 36 to 51; swap 5.3 of 6.1 GB afterwards |

The three runs differ by a factor of seven on near-identical work (one batch of one document each), and the slowdown coincides with the machine's load average and swap use, which grew while the run went on. I did not separate this run's own load from other jobs on this Mac, so these are timings on a loaded machine, not speeds of the model. Memory: one `ps -Ao rss,comm -r` sample mid-run showed 1.2 GB resident; the maximum resident set of the 1.1 run was 1.74 GB. No peak was measured for this script.
