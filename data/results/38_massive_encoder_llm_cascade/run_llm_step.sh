#!/bin/bash
# usage: run_llm_step.sh LIMIT  (per-language cap; resumable)
cd "$(dirname "$0")"
for l in en-US de-DE fr-FR es-ES it-IT; do ../../../.venv/bin/python -u llm_record.py $l $1 4; done
