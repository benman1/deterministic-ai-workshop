# Book listings

Runnable listings for chapters 1 and 2 of the book. Each `chNN_listings.py` holds the listings as cells that start with `# %% Listing N.M: title`. `run_listings.py` runs them in order and writes an executed notebook with the output saved next to each cell.

```
python book/run_listings.py book/ch01_listings.py book/ch01_listings.ipynb
python book/run_listings.py book/ch02_listings.py book/ch02_listings.ipynb
```

Run from the repository root. Both read the public data over HTTPS; the first run also downloads `BAAI/bge-small-en-v1.5` (about 130 MB).

Chapter 2 last run: 23 December 2026 (22 listings: the hosted model's answers now load in listing 2.11 before the labeler check; McNemar's test moved to 2.16 and adds the mid-p value and an interval on the paired difference; 2.17 is new and computes the paired messages needed to detect a gain and the power of 200 messages; the old 2.16 to 2.20 are now 2.18 to 2.22), Apple M2, Python 3.11, environment installed from `requirements.lock`; the p95 timing in listing 2.15 printed 13 ms.

Chapter 3 last run: 23 December 2026 (13 listings; 3.11 to 3.13 added the same day: the fill-in check as an assertion, the same check failing on a ModernBERT built from its config with random weights, and an int8 `quantize_dynamic` copy of bge-small compared with the original, 197 of 200 routes unchanged and 191 against 194 correct), Apple M2, Python 3.11, torch 2.2.2, transformers 4.57.6, environment installed from `requirements.lock`; listing 3.3 reads `data/route_descriptions.json`, listing 3.10 downloads ModernBERT-base (about 600 MB). Timings in listing 3.8 vary between runs and machines (median 10.8 to 12.6 ms across four runs on the M2; the saved notebook shows 10.8 ms); the price per hour in listing 3.9 is a placeholder for your own machine's price. Listing 3.13 sets the `qnnpack` quantization engine, which ARM CPUs need.

Chapter 1 last run: 23 December 2026 (listing 1.3 now asserts that no scenario appears in two splits and prints scenarios per split; listing 1.4 pins the encoder to commit 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a), Apple M2, Python 3.11.18, run once from `requirements.txt` and once from `requirements.lock` with identical counts, matching the 12 December run; the median in listing 1.5 printed 11 and 12 ms.

Earlier run: 12 December 2026 (listing 1.9 preview shortened to 60 characters), CPU only (Intel Core i7-7567U, four logical cores), Python 3.11.13, numpy 1.26.4, scipy 1.17.1, scikit-learn 1.8.0, sentence-transformers 3.4.1, nbformat 5.11.1. Each listing has 15 lines or fewer and lines of 75 characters or fewer. Timings and the simulations in listings 2.7, 2.15, 2.20 and 2.21 move slightly between runs.
