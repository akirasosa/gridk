"""Measurements on a fresh Colab machine: colab run --gpu T4 colab.py"""
import os
import subprocess
import threading
import time


def sh(c):
    p = subprocess.Popen(c, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end='', flush=True)
    print(f'[{p.wait()}]', flush=True)


def tick():
    while True:
        time.sleep(20)
        print('.', flush=True)


threading.Thread(target=tick, daemon=True).start()
os.chdir('/content' if os.path.isdir('/content') else '/tmp')
sh('nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; nproc; free -g | sed -n 2p; grep -m1 "model name" /proc/cpuinfo')
sh('git clone -q --depth 1 -b claude/project-thread-m7m7nh https://github.com/akirasosa/gridk g; git -C g log --oneline -1; pip install -q "gridk==0.2.0" 2>&1 | tail -1')
# the sources of the branch with the library for the CPU of the release, which has not changed
sh("""cd g && cp $(cd /; python -c 'import gridk,os;print(os.path.dirname(gridk.__file__))')/_gridk*.so gridk/ && mkdir gridk/cuda/src &&
cp src/cuda/* src/pairs.h src/isa.h src/gridk.h src/boys_tables.h gridk/cuda/src/ && python tools/gen_cuda.py gridk/cuda/src/kernels_gpu.inc && python tools/gen_j_cuda.py gridk/cuda/src/kernels_j_gpu.inc""")
for a in ('ibuprofen --forces', 'imatinib --forces', 'rapamycin --forces', 'trpcage --charge 1 --forces'):
    sh(f'PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=g python g/bench/gpu.py {a}')
