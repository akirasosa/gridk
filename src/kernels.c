/* Compiled once per instruction set with -DISA=<name>.
   Operators: 0 = 1/r, 1 = erf(w r)/r, 2 = a/r + b erf(w r)/r. */
#include "gridk.h"
#include "simd.h"
#define CAT_(a,b) a##b
#define CAT(a,b) CAT_(a,b)
INL void boys_lr(const int L,vd r2,const prim*q,vd*B){
 const vd w=SET1(q->th2);boys(L,SET1(q->p*q->th2)*r2,SET1(q->plr),B);vd s=w;
 #pragma GCC unroll 10
 for(int m=1;m<=L;m++){B[m]=B[m]*s;s=s*w;}}
INL void boys_mix(const int L,vd r2,const prim*q,vd*B){
 vd C[2*LMAX+1];boys_lr(L,r2,q,C);boys(L,SET1(q->p)*r2,SET1(q->pref),B);
 #pragma GCC unroll 10
 for(int m=0;m<=L;m++)B[m]=B[m]+C[m];}
#define KN(n) n##_c
#define BOYS(L,r2,q,B) boys(L,SET1(q->p)*(r2),SET1(q->pref),B)
#include "kernels.inc"
#undef KN
#undef BOYS
#define KN(n) n##_l
#define BOYS boys_lr
#include "kernels.inc"
#undef KN
#undef BOYS
#define KN(n) n##_m
#define BOYS boys_mix
#include "kernels.inc"
const ktab CAT(gridk_table_,ISA)[3]={table_c,table_l,table_m};
