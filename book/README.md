# Book listings

Runnable listings for chapters 1 and 2 of the book. Each `chNN_listings.py` holds the listings as cells that start with `# %% Listing N.M: title`. `run_listings.py` runs them in order and writes an executed notebook with the output saved next to each cell.

```
python book/run_listings.py book/ch01_listings.py book/ch01_listings.ipynb
python book/run_listings.py book/ch02_listings.py book/ch02_listings.ipynb
```

Run from the repository root. Both read the public data over HTTPS; the first run also downloads `BAAI/bge-small-en-v1.5` (about 130 MB).

Chapter 2 last run: 25 December 2026 (16 listings, after cutting old listings 2.5 to 2.7 on interval coverage and the percentile bootstrap, and old 2.18 to 2.20 on two independent rates, the z-test and a p95 permutation test, to shorten the chapter; the rest are renumbered and listing 2.13 now imports `binom` itself), Apple M2, Python 3.11.18, environment installed from `requirements.lock`; the p95 timing in listing 2.12 printed 13 ms. The cut code is in the git history before this date.

Chapter 3 last run: 24 December 2026 (17 listings on an Apple M2, Python 3.11, torch 2.2.2, transformers 4.57.6, qnnpack). Added on 24 December: 3.8 and 3.9 (calibration error against regularization strength), 3.11 (time per message in batches of 32), 3.17 (int8 against fp32 timing); 3.16 now calls torch.ao.quantization.

Chapter 4 last run: 25 December 2026 (22 listings: heads, a seeded fine-tuning loop with warmup and best-epoch selection on calibration macro-F1, five seeds of full fine-tuning and of LoRA, class-balanced weights on a skewed training set, a long-thread test, near-duplicates across a random split, a pass/fail contract, negative flips between two models, the training-set hash and CPU time per message), Apple M2 CPU, Python 3.11.18, environment from `requirements.lock` with peft 0.22.0 added; about 45 minutes in all. Full fine-tuning gave 0.975 for seed 0 in two runs and 0.970 in one earlier run with the same seed, so a rerun can move by one test message; timings vary with load.

Chapter 1 last run: 23 December 2026 (listing 1.3 now asserts that no scenario appears in two splits and prints scenarios per split; listing 1.4 pins the encoder to commit 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a), Apple M2, Python 3.11.18, run once from `requirements.txt` and once from `requirements.lock` with identical counts, matching the 12 December run; the median in listing 1.5 printed 11 and 12 ms.

Earlier run: 12 December 2026 (listing 1.9 preview shortened to 60 characters), CPU only (Intel Core i7-7567U, four logical cores), Python 3.11.13, numpy 1.26.4, scipy 1.17.1, scikit-learn 1.8.0, sentence-transformers 3.4.1, nbformat 5.11.1. Each listing has 15 lines or fewer and lines of 75 characters or fewer. Timings and the simulations in listings 2.7 and 2.15 move slightly between runs (chapter 2 numbering of 25 December 2026).
