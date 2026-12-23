# Book listings

Runnable listings for chapters 1 and 2 of the book. Each `chNN_listings.py` holds the listings as cells that start with `# %% Listing N.M: title`. `run_listings.py` runs them in order and writes an executed notebook with the output saved next to each cell.

```
python book/run_listings.py book/ch01_listings.py book/ch01_listings.ipynb
python book/run_listings.py book/ch02_listings.py book/ch02_listings.ipynb
```

Run from the repository root. Both read the public data over HTTPS; the first run also downloads `BAAI/bge-small-en-v1.5` (about 130 MB).

Chapter 2 last run: 22 December 2026 (20 listings: 2.1 to 2.3 and 2.20 are new, the rest renumbered), Apple M2, Python 3.11, same package versions as below; the p95 timing in listing 2.15 printed 10 and 16 ms in two runs.

Chapter 1 last run: 23 December 2026 (listing 1.3 now asserts that no scenario appears in two splits and prints scenarios per split; listing 1.4 pins the encoder to commit 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a), Apple M2, Python 3.11.18, run once from `requirements.txt` and once from `requirements.lock` with identical counts, matching the 12 December run; the median in listing 1.5 printed 11 and 12 ms.

Earlier run: 12 December 2026 (listing 1.9 preview shortened to 60 characters), CPU only (Intel Core i7-7567U, four logical cores), Python 3.11.13, numpy 1.26.4, scipy 1.17.1, scikit-learn 1.8.0, sentence-transformers 3.4.1, nbformat 5.11.1. Each listing has 15 lines or fewer and lines of 75 characters or fewer. Timings and the simulations in listings 2.4, 2.15 and 2.16 move slightly between runs.
