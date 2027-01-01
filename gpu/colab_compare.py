"""gridk on a GPU beside GPU4PySCF on a fresh Colab machine: colab run --gpu L4 colab_compare.py"""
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
sh('cd g/gpu && python gen_cuda.py kernels_gpu.inc && python gen_j_cuda.py kernels_j_gpu.inc && nvcc -std=c++17 -O3 -arch=native -shared -Xcompiler -fPIC -w seminumerical.cu -o /tmp/gpu.so')
for m in ('ibuprofen', 'imatinib', 'imatinib', 'rapamycin'):
    sh(f'PYTORCH_ALLOC_CONF=expandable_segments:True python g/gpu/device_scf.py /tmp/gpu.so {m} .1 .01')
sh('python -m venv --system-site-packages /tmp/v; /tmp/v/bin/pip install -q gpu4pyscf-cuda13x cupy-cuda13x 2>&1 | tail -2; /tmp/v/bin/pip list 2>/dev/null | grep -i "cupy\\|pyscf"')
for a in ('ibuprofen df', 'ibuprofen direct', 'imatinib df', 'imatinib direct'):
    sh(f'timeout 900 /tmp/v/bin/python g/gpu/compare.py {a} --force')
