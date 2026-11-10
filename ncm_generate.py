"""Summaries from the released NCM checkpoint on XSum test documents, one JSON line per document.

Next-concept modeling (NCM, arXiv 2610.14162) writes a summary by predicting the whole sentence at
once instead of one token at a time. This script runs the released XSum checkpoint on documents
`start..end-1` of the XSum test split and writes what the other systems in the study need to read the
same input: the article text the model saw, next to the summary it wrote.

    ~/ncm-study/.venv/bin/python ncm_generate.py --n 20
    ~/ncm-study/.venv/bin/python ncm_generate.py --start 20 --end 100 --out other.jsonl

It must run under the interpreter of `~/ncm-study/.venv` (torch 2.2.2, numpy 1.26). The module itself
imports only the standard library, so the tests run under the workshop interpreter with a fake model.

The input
    The data file holds each passage as 560 GPT-2 token ids: ids 0 to 511 are the article, followed by
    `<|pad|>` (50257) up to 512; ids 512 to 559 are the human reference summary, `<|endoftext|>` and
    padding. The model reads only the first 512. This script cuts there and pads a shorter list with
    `<|pad|>`, as NCM's own `scripts/eval_shard.py` does, so the article text it saves is exactly what
    the model was given and never the reference summary.

The output, one JSON object per line
    index           position of the document in the test split (0-based)
    article_tokens  GPT-2 tokens in the article, padding not counted; at most 512
    truncated       true when the 512 ids hold no padding, so the article may have been cut
    article         the article text decoded from those ids: the input the other systems must read
    summary         what NCM wrote (may be empty; an empty summary is kept, not skipped)
    seconds         wall seconds for the model call, divided by the number of documents in the batch
    batch_size      documents in that call (1 unless --batch-size says otherwise, or a retry ran it alone)

Decoding
    Everything is taken from the released `config/eval/xsum.yaml`: top-k 1 (greedy), a frequency
    penalty of 2.0 and an adjacency penalty of 5,4,0.5. The code is a copy of the document-conditional
    path of `scripts/eval_shard.py`. Nothing is sampled, so a repeat run gives the same text; the
    study checks that once on 20 documents.

Failures
    A document that raises is logged as `SKIP doc <index>: <error>` and left out. When a batch fails,
    its documents are retried one at a time first, so one bad document does not drop its neighbours.
    The skip count and the indices are printed at the end. The exit code is 1 only when no summary
    was produced.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, NamedTuple, Sequence, TextIO

ROOT = Path(__file__).resolve().parent
STUDY = Path.home() / "ncm-study"
NCM_PYTHON = "~/ncm-study/.venv/bin/python"
DEFAULT_OUT = ROOT / "data" / "results" / "26_ncm_faithfulness" / "ncm_summaries.jsonl"
PREVIEW = 5          # summaries repeated in the closing report so they can be read without scrolling


class UserError(Exception):
    """Something the person running the script can fix. The message names it and is shown as is."""


class Model(NamedTuple):
    items: Sequence[Sequence[int]]                   # one list of token ids per document
    generate: Callable[[list[list[int]]], list[str]]  # prefixes (already padded) -> one summary each
    decode: Callable[[list[int]], str]               # article ids without padding -> text
    pad_id: int
    prefix_len: int
    label: str                                       # what was loaded, for the log


class Result(NamedTuple):
    records: list[dict]
    skipped: list[tuple[int, str]]                   # (document index, error text)


# ---- pure helpers ----------------------------------------------------------------------------

def prefix_ids(ids: Sequence[int], pad_id: int, prefix_len: int) -> list[int]:
    """The first `prefix_len` ids, padded with `pad_id` when shorter (the evaluation script's rule)."""
    return (list(ids)[:prefix_len] + [pad_id] * prefix_len)[:prefix_len]


def make_record(index: int, ids: Sequence[int], summary: str, seconds: float, batch_size: int,
                decode: Callable[[list[int]], str], pad_id: int, prefix_len: int) -> dict:
    prefix = prefix_ids(ids, pad_id, prefix_len)
    article = [t for t in prefix if t != pad_id]
    return {
        "index": index,
        "article_tokens": len(article),
        "truncated": pad_id not in prefix,
        "article": decode(article),
        "summary": summary,
        "seconds": round(seconds, 3),
        "batch_size": batch_size,
    }


def resolve_range(start: int, end: int | None, n: int | None, total: int) -> tuple[int, int]:
    """Turn --start, --end (exclusive) and --n into a half-open range inside `total` documents."""
    if end is not None and n is not None:
        raise UserError("give --end or --n, not both")
    if start < 0:
        raise UserError(f"--start must be 0 or more, got {start}")
    stop = end if end is not None else (start + n if n is not None else total)
    if stop <= start:
        raise UserError(f"the range {start}..{stop} is empty")
    if stop > total:
        raise UserError(f"the range {start}..{stop} needs {stop} documents but the split has only {total} documents")
    return start, stop


def median_seconds(records: Sequence[dict]) -> float | None:
    return statistics.median(r["seconds"] for r in records) if records else None


def read_done(path: Path) -> set[int]:
    """Indices already in an output file. A damaged line stops the run: appending would hide it."""
    done: set[int] = set()
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                done.add(int(json.loads(line)["index"]))
            except (ValueError, KeyError, TypeError):
                raise UserError(f"{path} line {n} is not a summary record; fix or remove it before --resume") from None
    return done


def machine_state() -> str:
    """Load average and swap use, for the log. Reads only; never fails the run."""
    try:
        load = "load average " + ", ".join(f"{v:.1f}" for v in os.getloadavg())
    except OSError:
        load = "load average unknown"
    try:
        raw = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=5).stdout
        m = re.search(r"total = (\S+)\s+used = (\S+)", raw)
        swap = f"swap {m.group(2)} of {m.group(1)}" if m else "swap unknown"
    except (OSError, subprocess.SubprocessError):
        swap = "swap unknown"
    return f"{load}; {swap}"


def emit(log: TextIO, line: str) -> None:
    """One log line, flushed at once so a reader of the log sees it while the run is going."""
    log.write(line + "\n")
    log.flush()


def one_line(text: str, limit: int = 200) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


# ---- the loop --------------------------------------------------------------------------------

def generate_documents(model: Model, indices: Sequence[int], sink: TextIO, log: TextIO, batch_size: int = 1,
                       clock: Callable[[], float] = time.perf_counter) -> Result:
    """Summarize the documents at `indices`, writing a JSON line and a log line as each one finishes."""
    records: list[dict] = []
    skipped: list[tuple[int, str]] = []
    total = len(indices)

    def attempt(batch: list[int]) -> None:
        prefixes = [prefix_ids(model.items[i], model.pad_id, model.prefix_len) for i in batch]
        t0 = clock()
        try:
            summaries = model.generate(prefixes)
            if len(summaries) != len(batch):
                raise RuntimeError(f"the model returned {len(summaries)} summaries for {len(batch)} documents")
        except Exception as e:  # noqa: BLE001 - any failure of one document is logged and the run goes on
            if len(batch) > 1:
                for i in batch:
                    attempt([i])
                return
            reason = one_line(f"{type(e).__name__}: {e}")
            skipped.append((batch[0], reason))
            emit(log, f"SKIP doc {batch[0]}: {reason}")
            return
        seconds = (clock() - t0) / len(batch)
        for i, summary in zip(batch, summaries):
            rec = make_record(i, model.items[i], summary, seconds, len(batch), model.decode,
                              model.pad_id, model.prefix_len)
            sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
            sink.flush()
            records.append(rec)
            cut = "+" if rec["truncated"] else ""
            emit(log, f"[{len(records) + len(skipped)}/{total}] doc {i} tokens {rec['article_tokens']}{cut} "
                      f"{rec['seconds']:.1f} s: {one_line(summary) or '(empty)'}")

    for s in range(0, total, batch_size):
        attempt(list(indices[s:s + batch_size]))
    return Result(records, skipped)


def report(records: Sequence[dict], skipped: Sequence[tuple[int, str]], log: TextIO) -> None:
    med = median_seconds(records)
    emit(log, f"summaries written: {len(records)}")
    emit(log, f"median seconds per summary: {'n/a' if med is None else f'{med:.2f}'}")
    if records:
        emit(log, f"first {min(PREVIEW, len(records))} summaries:")
        for r in records[:PREVIEW]:
            emit(log, f"  doc {r['index']}: {one_line(r['summary']) or '(empty)'}")
    where = f" (docs {', '.join(str(i) for i, _ in skipped)})" if skipped else ""
    emit(log, f"skipped: {len(skipped)}{where}")


# ---- the real model --------------------------------------------------------------------------

def need(path: Path, what: str, flag: str, is_dir: bool = False) -> None:
    if not (path.is_dir() if is_dir else path.is_file()):
        raise UserError(f"{what} not found: {path} (set {flag})")


def ncm_commit(root: Path) -> str:
    try:
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "--short=10", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def load_ncm(args: argparse.Namespace) -> Model:
    """Load tokenizer, generator and data as NCM's eval_shard.py does, on CPU. Raises UserError."""
    ncm_root, config = Path(args.ncm_root).expanduser(), Path(args.config).expanduser()
    ck, dd = Path(args.checkpoint_dir).expanduser(), Path(args.data_dir).expanduser()
    need(ncm_root, "NCM source directory", "--ncm-root", is_dir=True)
    need(config, "config file", "--config")
    need(ck, "checkpoint directory", "--checkpoint-dir", is_dir=True)
    need(dd, "data directory", "--data-dir", is_dir=True)
    try:
        import pickle

        import torch
        from omegaconf import OmegaConf
    except ImportError as e:
        raise UserError(f"cannot import {e.name}; run this script with {NCM_PYTHON}") from None

    try:
        cfg = OmegaConf.load(config)
        gen = cfg.generation
        tok_file, gen_file = cfg.checkpoints.tokenizer, cfg.checkpoints.generator
        data_file = cfg.data[cfg.eval.get("split", "test")]
        prefix_len = int(cfg.model.prefix_len)
        temp, top_k, top_p = float(gen.get("temperature", 1.0)), int(gen.get("top_k", 1)), float(gen.get("top_p", 0.0))
        cfg_scale = float(gen.get("cfg_scale", 0.0))
        freq = float(gen.get("frequency_penalty", 0.0))
        adj_spec = str(gen.get("adjacency_penalty", "") or "")
        allow_spec = str(gen.frequency_allowance) if gen.get("frequency_allowance") else None
        cut_at_eos = bool(gen.get("cut_at_eos", True))
        if gen.get("level0_unigram") or cfg.model.get("predict_level0"):
            raise ValueError("this script covers the document-conditional XSum configuration only")
    except Exception as e:  # noqa: BLE001 - a config that lacks a key is the person's to fix
        raise UserError(f"config {config} cannot be used: {type(e).__name__}: {one_line(e)}") from None
    for path, what in ((ck / tok_file, "tokenizer checkpoint"), (ck / gen_file, "generator checkpoint"),
                       (dd / data_file, "data file")):
        need(path, what, "--checkpoint-dir" if path.parent == ck else "--data-dir")
    if allow_spec and ":" in allow_spec:
        need(ck / allow_spec.split(":", 1)[0], "frequency allowance file", "--checkpoint-dir")

    with (dd / data_file).open("rb") as f:   # the dataset's own file, loaded the way NCM's script loads it
        items = pickle.load(f)
    if not items or not all(isinstance(x, (list, tuple)) for x in items[:5]):
        raise UserError(f"{dd / data_file} does not hold one token-id list per document")
    resolve_range(args.start, args.end, args.n, len(items))      # fail on a bad range before the slow load

    sys.path.insert(0, str(ncm_root))
    try:
        from models.next_concept import NextConceptTransformer
        from tokenization.vqvae_tokenizer import VQVAETokenizer
    except ImportError as e:
        raise UserError(f"cannot import {e.name} from {ncm_root}; run this script with {NCM_PYTHON}") from None

    cfg.tokenizer.vqvae.checkpoint_path = str(ck / tok_file)
    tk = VQVAETokenizer.from_config(cfg.tokenizer)
    tk.vqvae = tk.vqvae.cpu().eval()
    net = NextConceptTransformer(vqvae_local=tk.vqvae, config=cfg.model).cpu()
    sd = torch.load(ck / gen_file, map_location="cpu", weights_only=False)
    net.load_state_dict(sd["model"], strict=True)
    net.eval()
    eos, pad = tk.pre_tokenizer.eos_token_id, tk.pre_tokenizer.pad_token_id

    allow = None
    if allow_spec:
        path, ref = allow_spec.split(":", 1) if ":" in allow_spec else (allow_spec, "")
        obj = sd if path == gen_file else torch.load(ck / path, map_location="cpu", weights_only=False)
        for k in filter(None, ref.split(".")):
            obj = obj[k]
        allow = obj.double()
    adj = [float(v) for v in adj_spec.split(",")] if adj_spec else None

    def pick_tokens(logits):
        """Greedy choice with NCM's frequency and adjacency penalties (copied from eval_shard.py)."""
        if freq <= 0 and not adj:
            return logits.argmax(-1)
        b, t_len, v = logits.shape
        lg = logits.double()
        allowance = (allow[:v] * t_len)[None, :] if allow is not None else None
        al = adj[0] if adj else 0.0
        aw = int(adj[1]) if adj and len(adj) > 1 else 1
        ad = adj[2] if adj and len(adj) > 2 else 1.0
        cnt = torch.zeros(b, v, dtype=torch.float64)
        out = torch.empty(b, t_len, dtype=torch.long)
        hist = []
        for t in range(t_len):
            step = lg[:, t, :].clone()
            if freq > 0:
                step -= freq * ((cnt - allowance).clamp_min(0.0) if allowance is not None else cnt)
            for j, h in enumerate(reversed(hist[-aw:])):
                step.scatter_add_(1, h[:, None], torch.full((b, 1), -al * ad ** j, dtype=torch.float64))
            p = step.argmax(-1)
            out[:, t] = p
            hist.append(p)
            cnt.scatter_add_(1, p[:, None], torch.ones(b, 1, dtype=torch.float64))
        return out

    def summary_text(ids):
        ids = list(ids)
        if cut_at_eos and eos in ids:
            ids = ids[:ids.index(eos)]
        return tk.pre_tokenizer.decode([t for t in ids if t not in (eos, pad)], skip_special_tokens=True)

    def generate(prefixes):
        with torch.no_grad():
            g = net.generate(None, torch.tensor(prefixes), temperature=temp, top_k=top_k, top_p=top_p,
                             cfg_scale=cfg_scale, cfg_null_eos=eos)
            _, zl = tk.vqvae.vq.idx_to_zhats(g, return_zlevels=True)
            return [summary_text(r) for r in pick_tokens(tk.vqvae.decoder(zl[-1])).tolist()]

    def article_text(ids):
        return tk.pre_tokenizer.decode(list(ids), skip_special_tokens=True)

    label = (f"NCM commit {ncm_commit(ncm_root)}, torch {torch.__version__}, checkpoint {ck}, "
             f"top_k {top_k}, frequency_penalty {freq}, adjacency_penalty {adj_spec or 'none'}")
    return Model(items, generate, article_text, pad, prefix_len, label)


# ---- command line ----------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ncm_generate.py", description="Run the released NCM XSum checkpoint on test "
                                "documents and write one JSON line per summary, with the article text it read.")
    p.add_argument("--start", type=int, default=0, help="first document index; default 0")
    p.add_argument("--end", type=int, default=None, help="one past the last document index")
    p.add_argument("--n", type=int, default=None, help="number of documents from --start (instead of --end)")
    p.add_argument("--batch-size", type=int, default=1, help="documents per model call; default 1, so seconds are per document")
    p.add_argument("--out", default=str(DEFAULT_OUT), help=f"JSONL file to write; default {DEFAULT_OUT.relative_to(ROOT)}")
    p.add_argument("--resume", action="store_true", help="append to an existing --out and skip indices already in it")
    p.add_argument("--ncm-root", default=os.environ.get("NCM_ROOT", str(STUDY / "ncm")), help="clone of HazyResearch/ncm")
    p.add_argument("--config", default=None, help="NCM eval config; default <ncm-root>/config/eval/xsum.yaml")
    p.add_argument("--checkpoint-dir", default=str(STUDY / "artifacts" / "xsum"), help="folder with tokenizer.pt and generator.pt")
    p.add_argument("--data-dir", default=str(STUDY / "data" / "xsum"), help="folder with passages.pickle")
    return p


def main(argv: list[str] | None = None, loader: Callable[[argparse.Namespace], Model] = load_ncm,
         log: TextIO | None = None) -> int:
    log = log or sys.stdout
    args = build_parser().parse_args(argv)
    if args.config is None:
        args.config = str(Path(args.ncm_root).expanduser() / "config" / "eval" / "xsum.yaml")
    out = Path(args.out)
    try:
        if args.batch_size < 1:
            raise UserError(f"--batch-size must be 1 or more, got {args.batch_size}")
        done: set[int] = set()
        if out.exists():
            if not args.resume:
                raise UserError(f"{out} already exists; add --resume to continue it or choose another --out")
            done = read_done(out)
        model = loader(args)
        start, stop = resolve_range(args.start, args.end, args.n, len(model.items))
        indices = [i for i in range(start, stop) if i not in done]
        emit(log, f"ncm_generate: documents {start}..{stop - 1} of {len(model.items)}, batch size {args.batch_size}")
        emit(log, f"model: {model.label}")
        emit(log, f"machine: {machine_state()}")
        emit(log, f"output: {out}; already done: {len(done & set(range(start, stop)))}; to do: {len(indices)}")
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a" if args.resume else "w", encoding="utf-8") as sink:
            res = generate_documents(model, indices, sink, log, args.batch_size)
    except UserError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    report(res.records, res.skipped, log)
    emit(log, f"machine: {machine_state()}")
    return 0 if res.records or not indices else 1


if __name__ == "__main__":
    sys.exit(main())
