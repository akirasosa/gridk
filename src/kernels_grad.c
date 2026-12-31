/* Force kernels. Compiled once per instruction set with -DISA=<name>. Operators as in kernels.c. */
#include "gridk.h"
#include "simd.h"
#include "boys_ops.h"
#define CAT_(a,b) a##b
#define CAT(a,b) CAT_(a,b)
#define KN(n) n##_c
#define BOYS(L,r2,q,B) boys(L,SET1(q->p)*(r2),SET1(q->pref),B)
#include "kernels_grad.inc"
#undef KN
#undef BOYS
#define KN(n) n##_l
#define BOYS boys_lr
#include "kernels_grad.inc"
#undef KN
#undef BOYS
#define KN(n) n##_m
#define BOYS boys_mix
#include "kernels_grad.inc"
#undef KN
#define KN(n) j##n
#define BOYSJ boys_j
#include "kernels_jgrad.inc"
const gtab CAT(gridk_gtable_,ISA)[3]={gtable_c,gtable_l,gtable_m};
const jgtab*const CAT(gridk_jgtable_,ISA)=&jgtable;
