import os
import platform
import shutil
import subprocess
import sys

from setuptools import Extension, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_ext import build_ext

ISA = {'generic': []}
if platform.machine() in ('x86_64', 'AMD64'):
    ISA.update(avx2=['-march=x86-64-v3'], avx512=['-march=x86-64-v4', '-mprefer-vector-width=512'])
elif sys.platform == 'darwin':
    ISA['generic'] = ['-mcpu=apple-m1']


CUDA = [f'src/{s}' for s in ('cuda/seminumerical.cu', 'cuda/coulomb.cuh', 'pairs.h', 'isa.h', 'gridk.h', 'boys_tables.h')]


class Build(build_ext):
    def build_extension(self, ext):
        out = os.path.abspath(self.get_ext_fullpath(ext.name))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        os.makedirs(self.build_temp, exist_ok=True)
        cc, cxx = os.environ.get('CC', 'cc'), os.environ.get('CXX', 'c++')
        opt, jobs, objs = ['-fPIC', '-Isrc', '-c'], [], []
        for isa, flags in ISA.items():
            for src in ('kernels', 'kernels_j', 'kernels_grad'):
                objs.append(os.path.join(self.build_temp, f'{src}_{isa}.o'))
                # the kernels are written with vectors: -O3 takes longer to compile and is not faster
                jobs.append([cc, *opt, '-O2', '-ffast-math', *flags, f'-DISA={isa}', f'src/{src}.c', '-o', objs[-1]])
                if src != 'kernels_j':
                    objs.append(os.path.join(self.build_temp, f'{src}32_{isa}.o'))
                    jobs.append([*jobs[-1][:-1], objs[-1], '-DSINGLE'])
        for src in ('driver', 'coulomb', 'gradient'):
            objs.append(os.path.join(self.build_temp, src+'.o'))
            jobs.append([cxx, *opt, '-O3', '-std=c++17', *(f'-DHAVE_{i}' for i in ISA), f'src/{src}.cc', '-o', objs[-1]])
        procs = [subprocess.Popen(j) for j in jobs]
        if any([p.wait() for p in procs]):
            raise RuntimeError('compilation failed')
        subprocess.check_call([cxx, '-shared', '-pthread', *objs, '-o', out])
        self.cuda_sources(os.path.join(os.path.dirname(out), 'cuda', 'src'))

    @staticmethod
    def cuda_sources(to):
        """What gridk.cuda compiles on the machine with the GPU."""
        os.makedirs(to, exist_ok=True)
        for f in CUDA:
            shutil.copy(f, to)
        for gen, name in (('gen_cuda', 'kernels_gpu.inc'), ('gen_j_cuda', 'kernels_j_gpu.inc')):
            subprocess.check_call([sys.executable, f'tools/{gen}.py', os.path.join(to, name)])


class Wheel(bdist_wheel):
    def get_tag(self):  # the library is loaded with ctypes and does not depend on the Python version
        return 'py3', 'none', super().get_tag()[2]


sources = [f'src/{s}' for s in ('kernels.c', 'kernels_j.c', 'kernels_grad.c', 'driver.cc', 'coulomb.cc', 'gradient.cc')]
headers = [f'src/{s}' for s in ('gridk.h', 'isa.h', 'simd.h', 'simd32.h', 'boys_tables.h', 'boys_tables32.h', 'boys_ops.h', 'pairs.h', 'coulomb.h', 'kernels.inc', 'kernels_j.inc',
                                 'kernels_grad.inc', 'kernels_jgrad.inc')]
setup(packages=['gridk', 'gridk.cuda'], ext_modules=[Extension('gridk._gridk', sources, depends=headers+CUDA)], cmdclass={'build_ext': Build, 'bdist_wheel': Wheel})
