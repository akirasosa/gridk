#pragma once
#define BLK 128  /* grid points per block */
#define LMAX 4
/* Types of the exchange kernels, in double (no suffix) and single precision (suffix 32).
   prim: one primitive pair. pref multiplies 1/r and plr multiplies erf(w r)/r; th2 = w^2/(w^2+p).
   kfun and gfun: kernels for K and for forces, see tools/gen.py and tools/gen_grad.py.
   Tables are indexed by [la(la+1)/2+lb][single primitive pair][same centre]. */
#define KERNEL_TYPES(real,s)\
typedef struct{real P[3],PA[3],h,p,pref,plr,th2;}prim##s;\
typedef void(*kfun##s)(const real*R,int K,const prim##s*,const real*AB,const real*Fa,const real*Fb,real*Ga,real*Gb);\
typedef const kfun##s(*ktab##s)[2][2];\
typedef void(*gfun##s)(const real*R,const real*W,int K,const prim##s*,const real*b2,const real*AB,real m,const real*Fa,const real*Fb,real*Ga,real*Gb,real*gR,real*fA,real*fB);\
typedef const gfun##s(*gtab##s)[2][2];
KERNEL_TYPES(double,)
KERNEL_TYPES(float,32)

/* Coulomb kernels, see tools/gen_j.py. Q: [4][ld] centres and exponents, n of them padded to a multiple of 8. */
#define LAUX 5
typedef void(*jfun)(int n,double p,const double*P,const double*Q,int ld,const double*in,double*out);
typedef jfun jtab[2][2*LMAX+1][LAUX+1]; /* [0 density, 1 potential][bra degree][auxiliary degree] */

/* Coulomb forces, see tools/gen_jgrad.py. */
typedef void(*jgfun)(int n,double p,const double*P,const double*Q,int ld,const double*c,const double*H,double*V,double*f);
typedef jgfun jgtab[2*LMAX+1][LAUX+1];
