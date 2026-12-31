/* Compiled once per instruction set with -DISA=<name>.
   Operators: 0 = 1/r, 1 = erf(w r)/r, 2 = a/r + b erf(w r)/r. */
#include "gridk.h"
#include "simd.h"
#include "boys_ops.h"
#define CAT_(a,b) a##b
#define CAT(a,b) CAT_(a,b)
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
