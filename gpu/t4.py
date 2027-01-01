"""Run the benchmark on a fresh Colab machine: colab run --gpu T4 t4.py"""
import os
import subprocess
import threading
import time


def sh(c):
    p = subprocess.Popen(c, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end='', flush=True)
    print(f'[{p.wait()}]', flush=True)


def tick():  # colab run gives up after a while without output
    while True:
        time.sleep(20)
        print('.', flush=True)


threading.Thread(target=tick, daemon=True).start()
os.chdir('/content' if os.path.isdir('/content') else '/tmp')
sh('nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv,noheader; nvcc --version | tail -2; nproc; grep -m1 "model name" /proc/cpuinfo; free -g | sed -n 2p')
sh('git clone -q --depth 1 -b claude/project-thread-m7m7nh https://github.com/akirasosa/gridk g; pip install -q "gridk==0.2.0" 2>&1 | tail -1')
N = 'nvcc -std=c++17 -O3 -arch=sm_75 -shared -Xcompiler -fPIC -w g/gpu/seminumerical.cu'
sh(f'python g/gpu/gen_cuda.py g/gpu/kernels_gpu.inc && ({N} -o /tmp/big.so & {N} -DSMALL_TILES=1 -o /tmp/small.so; wait); ls -la /tmp/*.so')
B = 'python g/gpu/bench.py'
sh(f'{B} /tmp/big.so ibuprofen 1 --cpu --force')
sh(f'{B} /tmp/small.so ibuprofen 1 --force')
sh(f'{B} /tmp/big.so imatinib 1 --force')
sh('python g/gpu/products.py')
