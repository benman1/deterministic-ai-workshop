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
