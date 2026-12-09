#!/bin/bash
set -e
D=/root/kvtest/ort; mkdir -p $D/m; cd $D
[ -d venv ] || python3 -m venv venv
./venv/bin/pip install -q onnxruntime onnx onnx-ir numpy tokenizers 2>&1 | tail -2
for f in model.onnx tokenizer.json; do [ -f m/$f ] || curl -sfL -o m/$f https://huggingface.co/optimum/distilbert-base-uncased-finetuned-sst-2-english/resolve/main/$f; done
ls -la m | awk '{print $5, $9}' | tail -3
./venv/bin/python /root/kvtest/ort_quantized_encoder_probe.py $D/m
