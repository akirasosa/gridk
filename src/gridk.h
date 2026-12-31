#pragma once
#define BLK 128  /* grid points per block */
#define LMAX 4
/* One primitive pair. pref multiplies 1/r and plr multiplies erf(w r)/r; th2 = w^2/(w^2+p). */
typedef struct{double P[3],PA[3],h,p,pref,plr,th2;}prim;
typedef void(*kfun)(const double*R,int K,const prim*,const double*AB,const double*Fa,const double*Fb,double*Ga,double*Gb);
/* index: [la(la+1)/2+lb][single primitive pair][same centre] */
typedef const kfun(*ktab)[2][2];

/* Coulomb kernels, see tools/gen_j.py. Q: [4][ld] centres and exponents, n of them padded to a multiple of 8. */
#define LAUX 5
typedef void(*jfun)(int n,double p,const double*P,const double*Q,int ld,const double*in,double*out);
typedef jfun jtab[2][2*LMAX+1][LAUX+1]; /* [0 density, 1 potential][bra degree][auxiliary degree] */

/* Kernels for forces, see tools/gen_grad.py and tools/gen_jgrad.py. Indices as above. */
typedef void(*gfun)(const double*R,const double*W,int K,const prim*,const double*b2,const double*AB,double m,const double*Fa,const double*Fb,double*Ga,double*Gb,double*gR,double*fA,double*fB);
typedef const gfun(*gtab)[2][2];
typedef void(*jgfun)(int n,double p,const double*P,const double*Q,int ld,const double*c,const double*H,double*V,double*f);
typedef jgfun jgtab[2*LMAX+1][LAUX+1];
