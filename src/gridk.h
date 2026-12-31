#pragma once
#define BLK 128  /* grid points per block */
#define LMAX 4
/* One primitive pair. pref multiplies 1/r and plr multiplies erf(w r)/r; th2 = w^2/(w^2+p). */
typedef struct{double P[3],PA[3],h,p,pref,plr,th2;}prim;
typedef void(*kfun)(const double*R,int K,const prim*,const double*AB,const double*Fa,const double*Fb,double*Ga,double*Gb);
/* index: [la(la+1)/2+lb][single primitive pair][same centre] */
typedef const kfun(*ktab)[2][2];
