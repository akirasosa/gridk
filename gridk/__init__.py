"""Fast seminumerical exchange for PySCF on CPUs.

>>> from gridk import cosx
>>> mf = cosx(dft.RKS(mol, xc='wb97m-v'))
>>> mf.kernel()
"""
from .engine import Engine, isa, num_threads
from .pyscf_plugin import cosx

__all__ = ['Engine', 'cosx', 'isa', 'num_threads']
