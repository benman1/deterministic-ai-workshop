# Data manifest, probe 38

| File | Size | SHA-256 | Source | Fetched |
|---|---|---|---|---|
| massive.tar.gz (git-ignored) | 40,251,390 bytes | 4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577 | https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz | 8 December 2026 |

A copy is kept in the book project at `docs/artifacts/massive-1.1/`. `prepare.py` rebuilds `data.json` (git-ignored, 5 MB) from the extracted `raw/1.1/data/*.jsonl` with seed 0. Dataset license CC BY 4.0 (Hugging Face dataset card, `AmazonScience/massive`, checked 8 December 2026). Encoder: `intfloat/multilingual-e5-small`, MIT (Hugging Face API, checked 8 December 2026). The encoder step ran on a Linux server with torch 2.15.0+cpu, sentence-transformers 6.3.0 and scikit-learn 1.9.1, not the laptop's pinned versions in `requirements.txt`; embeddings (`enc_*.npz`, git-ignored) were not copied back, `probs_*.npz` were.
