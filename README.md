# Workshop notebooks: Deterministic AI on CPUs, and a Private, Local LLM System

Companion code for two Packt live workshops and for the book *Deterministic by Design*:

- *Deterministic AI on CPUs: Build low-latency LLM workflows* (30 October 2026): notebooks 00 to 19 (several also produce numbers the second workshop quotes). You build one claims-and-triage router for **Meridian**, a fictional travel company, on a laptop CPU: a small encoder decides, a conformal gate checks, a LangGraph state machine acts, and an LLM sees only the messages the gate refuses.
- *Build and Run a Private, Local LLM System: Quantized, Offline and Auditable* (12 December 2026): notebooks 29 and 30, the `private_local_llm` package, `cost_sheet.py` and the airlock check. You quantize a model, gate it for release, run the same router with the network off and keep a hash-chained record of every decision. Jump to [the section below](#private-local-llm-workshop-12-december-2026).

## Setup

```bash
git clone https://github.com/benman1/deterministic-ai-workshop && cd deterministic-ai-workshop
uv venv --python 3.11 .venv
uv pip sync --python .venv/bin/python --index-strategy unsafe-best-match requirements.lock
.venv/bin/python -m ipykernel install --user --name deterministic-ai
.venv/bin/python -m pytest -q test_meridian.py        # 4 tests: splits, Wilson, cluster bootstrap
```

`requirements.lock` pins every package, including the dependencies of dependencies, for macOS, Linux and Windows, and takes torch from the PyTorch CPU index on Linux and Windows, so no NVIDIA packages are installed (checked on Linux on 23 December 2026: a fresh clone installed from the lockfile in 8 seconds with torch 2.2.2+cpu, and every chapter 1 listing printed the same counts as on macOS). It was generated from `requirements.txt` with the command at its top; regenerate it after changing `requirements.txt`. The flag `--index-strategy unsafe-best-match` lets uv take each package from whichever of the two indexes has the pinned version.

To install from the looser `requirements.txt` instead on Linux, add the PyTorch CPU index, or `uv` installs the CUDA build of torch and about 2.5 GB of NVIDIA packages that a CPU run never uses:

```bash
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

To run the notebooks, start JupyterLab from the repository directory and open `00_setup_and_data.ipynb`:

```bash
source .venv/bin/activate
jupyter lab
```

Pick the `deterministic-ai` kernel (Kernel, then Change Kernel). Run each notebook from the first cell to the last. In VS Code or Cursor, open the notebook file, choose the same kernel from the kernel picker, and use Run All.

Notebook 01's long-context cell needs about 4 GB of free memory at 8,192 tokens; on a machine with less, run `LONG_CONTEXT_MAX=1024` before starting Jupyter (a 7.7 GB shared server lost the kernel to the out-of-memory killer there).

The pins in `requirements.txt` are the last versions with wheels for an Intel Mac (torch 2.2.2, numpy 1.26, pyarrow 17). On Apple silicon or Linux, newer versions should work but are untested here.
Run each notebook from this directory, top to bottom. The first run downloads about 1.3 GB of models (bge-small, ModernBERT-base, LFM2.5-Encoder-230M).

## Private local LLM workshop (12 December 2026)

Companion material for the Packt live workshop *Build and Run a Private, Local LLM System: Quantized, Offline and Auditable*. Clone this repository, then:

| What | Where |
| :---- | :---- |
| Airlock check for a model file (SHA-256, format, chat template, bytes after the last tensor); 10 tests | `private_local_llm/airlock_check.py`, `private_local_llm/test_airlock_check.py` |
| Our probes cited on the slides: llama-server strace and network-namespace runs, KV-cache probes, chat template sanity, RAM by format | `private_local_llm/results/` |
| Quantization levels on the 200-message routing task: scripts, saved predictions, summary table | `gguf_levels/`, `data/results/28_gguf_levels/`, `RESULTS_gguf_levels.md` |
| Two non-Chinese 3B models on the same routing task | `data/results/39_alt_models_gate/` |
| Release gate, cost sheet | `gate.py`, `cost_sheet.py` |
| Workshop notebooks 29 and 30: quantize and gate a local model; run the cascade offline with records. Records module with 12 tests | `29_quantize_and_gate_a_local_llm.ipynb`, `30_offline_and_auditable_run.ipynb`, `private_local_llm/audit.py`, `private_local_llm/test_audit.py` |

Notebooks 29 and 30 start a local `llama-server`. They look for the llama.cpp build b12318 in `local_llm_bin/llama-b12318` (set `LLAMA_DIR` to use another folder) and for `local_llm_bin/Qwen3-0.6B-Q8_0.gguf` (set `GGUF`). The folder is git-ignored. For macOS on Intel:

```bash
mkdir -p local_llm_bin && cd local_llm_bin
gh release download b12318 -R ggml-org/llama.cpp -p "llama-b12318-bin-macos-x64.tar.gz" && tar xzf llama-b12318-bin-macos-x64.tar.gz
curl -L -o Qwen3-0.6B-Q8_0.gguf https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf
shasum -a 256 Qwen3-0.6B-Q8_0.gguf   # 9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031, the value the Hub lists
```

For other systems pick the matching archive name from the release page. To rebuild a notebook from the repo root: `.venv/bin/python build_notebook29.py` or `build_notebook30.py` (about 4 minutes each on a 4-core Intel laptop).

You also need a Qwen3-1.7B 4-bit GGUF file for the slide examples. The workshop hands out the file on a shared drive. Check a file before it enters your machine:

```bash
python private_local_llm/airlock_check.py MODEL.gguf --sha256 <hash from the model page>
python -m pytest -q private_local_llm/test_airlock_check.py
```

## Run order

| Notebook | What it does | Needs | Open |
| :---- | :---- | :---- | :---- |
| `00_setup_and_data` | Environment check, model download, the data, and a check that the LFM2.5 encoder's weights actually loaded | network | [GitHub](https://github.com/benman1/deterministic-ai-workshop/blob/main/00_setup_and_data.ipynb) |
| `01_encoders_and_baseline` | Frozen embeddings plus logistic regression for three encoders, with intervals; CPU latency; cost of long inputs | `00` | [GitHub](https://github.com/benman1/deterministic-ai-workshop/blob/main/01_encoders_and_baseline.ipynb) |
| `02_zero_shot_and_setfit` | Route descriptions as a zero-shot router; learning curve of a scoring head; SetFit against a prototype baseline over five seeds | `01` | [GitHub](https://github.com/benman1/deterministic-ai-workshop/blob/main/02_zero_shot_and_setfit.ipynb) |
| `03_calibration_and_conformal` | Reliability and ECE, temperature scaling, split conformal sets, the coverage-versus-automation curve, where the guarantee breaks | `01` | [GitHub](https://github.com/benman1/deterministic-ai-workshop/blob/main/03_calibration_and_conformal.ipynb) |
| `04_statistics_and_hard_negatives` | Exact coverage of Wilson, Wald and bootstrap intervals; McNemar; LLM-written hard negatives tested on held-out data | `01` | [GitHub](https://github.com/benman1/deterministic-ai-workshop/blob/main/04_statistics_and_hard_negatives.ipynb) |
| `05_langgraph_cascade` | The state machine: classify, gate, escalate, review, idempotent execute; scorecard against an LLM-only router | `01`, `03` | [GitHub](https://github.com/benman1/deterministic-ai-workshop/blob/main/05_langgraph_cascade.ipynb) |
| `06_quantization_and_release` | int8 quantization with a paired comparison, reproducibility check, and the release gate | `05` | [GitHub](https://github.com/benman1/deterministic-ai-workshop/blob/main/06_quantization_and_release.ipynb) |
| `07_policy_check` | The refund policy as named rules; a solver (Z3) checks a proposed action and names the rules in the way, and checks the rule list for conflicts and gaps; no model, runs in seconds | none | [GitHub](https://github.com/benman1/deterministic-ai-workshop/blob/main/07_policy_check.ipynb) |
| `08_guardrail_comparison` | An open injection classifier (archived repository) against the typed cascade on 96 injected messages; what each catches, what each costs, and the weak point of the slow tier | `01`, `03`; downloads one extra model (about 0.7 GB) | [GitHub](https://github.com/benman1/deterministic-ai-workshop/blob/main/08_guardrail_comparison.ipynb) |
| `09_word_substitution_attack` | A TextFooler-style word-swap attack (written from the paper's algorithm) on the encoder and the gate: how often swapping a few words makes the gate act on a wrong route, with a random-swap control and a model's read of whether the message keeps its meaning | `01`, `03`; downloads counter-fitted word vectors; needs NLTK data first (`.venv/bin/python -m nltk.downloader averaged_perceptron_tagger_eng stopwords`, which this laptop already had; the notebook does not fetch it); the full run took about 40 minutes on a shared laptop | [GitHub](https://github.com/benman1/deterministic-ai-workshop/blob/main/09_word_substitution_attack.ipynb) |
| `10_consensus_and_agreement` | Do voters that agree know more than one voter? Pairwise agreement and shared errors of three encoder heads and the recorded slow tier, then a consensus gate (act when the voters agree, send on when they do not) against the best single encoder and the conformal gate | `01`, `05` (cached embeddings and the recorded answers); about 5 seconds, no model is called | [GitHub](https://github.com/benman1/deterministic-ai-workshop/blob/main/10_consensus_and_agreement.ipynb) |
| `11_decision_heads_compared` | Why logistic regression? Six heads (logistic regression, linear SVM, neural net, prototype, gradient-boosted trees, nearest neighbors) on the same frozen embeddings: accuracy with Wilson intervals, the paired test against logistic regression, head time, and calibration before and after temperature scaling | `01`; about 30 seconds | [GitHub](https://github.com/benman1/deterministic-ai-workshop/blob/main/11_decision_heads_compared.ipynb) |
| `12_fallback_on_failure` | What happens when a tier fails: simulated slow-tier failures at four rates for four designs (a language model alone, with a retry, a cascade with no failure rule, a cascade that falls back to a person), the cost of falling back when the encoder is down, a test that every message ends with a typed outcome, and a recorded run of a small local model that writes a route as free text (how often it names a route outside the allowed eight) | `05`, `06`; about 20 seconds | [GitHub](https://github.com/benman1/deterministic-ai-workshop/blob/main/12_fallback_on_failure.ipynb) |
| `13_human_review_stage` | Who a reviewer should read first (errors found per messages read), how many acted messages a random audit needs, which messages a shadow run asks people to label, and a review tool that hides the model's pick until the reviewer commits | `05`, `10`; about 10 seconds | [GitHub](https://github.com/benman1/deterministic-ai-workshop/blob/main/13_human_review_stage.ipynb) |
| `14_perplexity_gate` | Whether a small language model's perplexity can gate unusual input: a threshold set from benign messages, then the share of fluent injections, word-swap attacks and out-of-scope messages above it, with AUROC, and the effect of message length | `08`, `09`; about 10 minutes on a loaded laptop (0.5B model, CPU) | [GitHub](https://github.com/benman1/deterministic-ai-workshop/blob/main/14_perplexity_gate.ipynb) |
| `15_similarity_vs_relevance` | Which of BM25, a sentence transformer, their fusion and a cross-encoder puts the right Meridian document first on 20 questions, then repeats ranking and the refusal gate on 197 questions (115 answerable, 82 unanswerable) read from saved scores; what happens when a superseded document is the nearer one; whether the best-document score can gate "no answer" | about 3 minutes on a loaded laptop (bge-small and bge-reranker-base, CPU); uses the policy and destination documents in `data/rag/` | [GitHub](https://github.com/benman1/deterministic-ai-workshop/blob/main/15_similarity_vs_relevance.ipynb) |
| `16_same_question_different_answer` | Why the same prompt at temperature 0 can give different answers: the Thinking Machines matrix test on a CPU, the same text scored alone and inside a batch in float32 and bfloat16, 48 "pick a random number" requests served alone and in batches, a closed choice with an escalation margin, a decision cache, and a graph of temperature against the number of distinct answers | `05` (the closed choice); about 2 hours on a loaded laptop (0.5B model, CPU); a bfloat16 pass takes tens of seconds, so every long cell prints per step | [GitHub](https://github.com/benman1/deterministic-ai-workshop/blob/main/16_same_question_different_answer.ipynb) |
| `17_grounding_checkers` | Whether a small checker can tell stale from current evidence: a relevance cross-encoder, an NLI model, HHEM and MiniCheck scored on 300 VitaminC flip pairs (Wilson intervals), a split-conformal gate that lets the checker decide alone or pass the example on, and six Meridian policy pairs with a date-rule baseline | `15`; re-analyzes the recorded scores and scores 50 fresh pairs on CPU (runtime not yet timed on a quiet machine) | [GitHub](https://github.com/benman1/deterministic-ai-workshop/blob/main/17_grounding_checkers.ipynb) |
| `18_distillation_and_self_training` | How far a small model gets when it trains on an LLM's labels instead of human labels (Banking77, 77 intents, 100, 500 and 2,000 examples, Wilson intervals and an exact McNemar test), how label errors hurt depending on where they fall, whether a larger labeling model closes the gap, whether a confidence threshold set on the teacher's labels is honest (temperature scaling on 400 LLM labels against 200 human labels), and whether self-training on the student's own confident predictions helps (four acceptance rules, three rounds). Part 2 fine-tunes the whole small encoder, adds a larger fine-tuned encoder as teacher with soft labels, prices each route and serves the student in int8 on CPU (its training runs take about two hours on four CPU cores and are read from recorded results) | `01`, `03`; about 12 minutes to embed on a loaded laptop, a few minutes for the rest (self-training reads the recorded run unless `RERUN` is set) | [GitHub](https://github.com/benman1/deterministic-ai-workshop/blob/main/18_distillation_and_self_training.ipynb) |
| `19_checking_claims_and_escalating` | Six recorded runs from 4 to 7 December 2026, recomputed and checked against each probe's own analysis (sections 1 to 3 below are the first three, sections 4 to 6 the reruns and the MiniCheck test): splitting an answer into claims before checking it (312 answers, whole answer against sentence split against a language-model claim list), four signals that send a small model's decision to a large one (code rules, the classifier's confidence, a separate entailment checker, random), and a refund flow with a fixed plan where small models read three message decisions and a large model answers on a trigger (task success, large-model calls per 1,000 tasks, the pre-set criterion that failed and the rule that fixed it, confirmed on a fresh split), then MiniCheck added to the cross-encoder score (the pre-set criterion fires), claim splitting rerun with a second writer, and the cascade rerun on free wording from a second writer. Summary of all six in `data/results/RESULTS_checking_and_escalation.md` | `17` (the checker), `07` (the policy); about 30 seconds, no model is called (scores and answers are read from `data/results/29_*` to `34_*`) | [GitHub](https://github.com/benman1/deterministic-ai-workshop/blob/main/19_checking_claims_and_escalating.ipynb) |
| `29_quantize_and_gate_a_local_llm` | Quantization by hand, the recorded 16, 8 and 4-bit results with intervals, a paired comparison and a release gate per build, and a live constrained-output test | `local_llm_bin/` (see above); `00` for the data | [GitHub](https://github.com/benman1/deterministic-ai-workshop/blob/main/29_quantize_and_gate_a_local_llm.ipynb) |
| `30_offline_and_auditable_run` | The encoder-first cascade with a local llama-server, outbound connections blocked, a manifest, an insert-only hash-chained decision log, replay, an evidence pack, a checklist and an escalation-rate alarm | `local_llm_bin/`; `00`, `01` | [GitHub](https://github.com/benman1/deterministic-ai-workshop/blob/main/30_offline_and_auditable_run.ipynb) |

Each notebook writes its numbers to `data/results/<notebook>.json`. The workshop slides quote those files.

## What is real, what is recorded

- **Meridian messages** (`data/meridian_triage.jsonl`) were written by Claude Haiku from route definitions. Labels are the generator's intent. **No person has verified the test split**, so every accuracy here is a measurement on synthetic text. A model read all 200 test messages on 27 October (`data/review/test_review.csv`, annotator column says so): it agrees with the generator on 195, differs on the five cancel-or-move-the-date messages (it labels the first thing asked, a date change), and flags 15 rows as ambiguous (three scenarios of five variants).
- **Slow-tier answers** (`data/llm/test_haiku_answers.jsonl`) are recorded Claude Haiku replies to the 200 test messages, produced once from the route descriptions without labels. They agree with the generator's labels on 190 of 200; the ten disagreements are two boundary scenarios (a message that asks to change the date before cancelling; a complaint that also asks for the price difference back), where either label can be defended. Notebook 05 replays them by message id; it makes no API call and measures no LLM latency or price.
- **Hard negatives** (`data/llm/hard_negatives.jsonl`) are 80 recorded Haiku messages. Their labels are unchecked.
- **Reproduction on another machine.** A fresh clone ran notebooks 00 to 06 on x86 Linux (4 vCPU, CPU-only torch 2.2.2). Every figure matched except ModernBERT's frozen-encoder accuracy: 184 of 200 there, against 185 of 200 on the Mac (0.920 against 0.925). Expect a one-message difference from floating-point details when you re-run.
- **Latency numbers** were taken on one Intel Core i7-7567U laptop (4 logical cores) that was running other work; notebook 06 stores the load average beside its numbers and the others record only the hardware. Re-run on your machine before quoting them.

## Layout

`meridian.py` holds the non-teaching helpers (loader, Wilson and cluster-bootstrap intervals, embeddings cache, timing). Everything the workshop teaches lives in notebook cells.
`data/cache/` (embeddings) is regenerated on first run and is not committed.

## License

MIT, see `LICENSE`. The model weights the notebooks download carry their own licenses (LFM2.5-Encoder-230M uses the LFM Open License v1.0).

## Colab notebooks

`colab/` holds two GPU experiments (a fine-tuned student for notebook 18, and a comparison of repairs for a small model that loops while thinking). See `colab/README.md`; they are untested on a Colab GPU.
