# Book listings

Runnable listings for chapters 1 and 2 of the book. Each `chNN_listings.py` holds the listings as cells that start with `# %% Listing N.M: title`. `run_listings.py` runs them in order and writes an executed notebook with the output saved next to each cell.

```
python book/run_listings.py book/ch01_listings.py book/ch01_listings.ipynb
python book/run_listings.py book/ch02_listings.py book/ch02_listings.ipynb
```

Run from the repository root. Both read the public data over HTTPS; the first run also downloads `BAAI/bge-small-en-v1.5` (about 130 MB).

Last run: 12 December 2026 (listing 1.9 preview shortened to 60 characters), CPU only (Intel Core i7-7567U, four logical cores), Python 3.11.13, numpy 1.26.4, scipy 1.17.1, scikit-learn 1.8.0, sentence-transformers 3.4.1, nbformat 5.11.1. Each listing has 15 lines or fewer and lines of 75 characters or fewer. Timings and the simulations in listings 2.4, 2.15 and 2.16 move slightly between runs.
