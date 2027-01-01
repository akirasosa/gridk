"""Whole SCFs on a fresh Colab machine: colab run --gpu T4 t4_scf.py"""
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
sh('nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; nproc')
sh('git clone -q --depth 1 -b claude/project-thread-m7m7nh https://github.com/akirasosa/gridk g; git -C g log --oneline -1; pip install -q "gridk==0.2.0" 2>&1 | tail -1')
sh('cd g/gpu && python gen_cuda.py kernels_gpu.inc && python gen_j_cuda.py kernels_j_gpu.inc && nvcc -std=c++17 -O3 -arch=sm_75 -shared -Xcompiler -fPIC -w seminumerical.cu -o /tmp/gpu.so')
for a in ('imatinib .1 .01', 'imatinib .1 .01', 'rapamycin .1 .01'):
    sh(f'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTORCH_ALLOC_CONF=expandable_segments:True python g/gpu/device_scf.py /tmp/gpu.so {a}')
