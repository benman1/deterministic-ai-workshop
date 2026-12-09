#!/bin/bash
cd /root/kvtest/ort && grep -m1 -o "avx512_vnni\|avx_vnni\|avx2" /proc/cpuinfo | sort -u | tr '\n' ' '; echo "<- cpu flags of interest (first match each)"; grep -c "avx512_vnni" /proc/cpuinfo | sed 's/^/avx512_vnni lines: /'
./venv/bin/python /root/kvtest/ort_int4_diagnosis.py /root/kvtest/ort/m
