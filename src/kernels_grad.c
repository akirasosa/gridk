/* Force kernels. Compiled once per instruction set with -DISA=<name>, and again with -DSINGLE. Operators as in kernels.c. */
#include "gridk.h"
#ifdef SINGLE
#include "simd32.h"
#define TABLE(n) CAT(n##32_,ISA)
#else
#include "simd.h"
#define TABLE(n) CAT(n##_,ISA)
#endif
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
const gtab TABLE(gridk_gtable)[3]={gtable_c,gtable_l,gtable_m};
#ifndef SINGLE
#undef KN
#define KN(n) j##n
#define BOYSJ boys_j
#include "kernels_jgrad.inc"
const jgtab*const CAT(gridk_jgtable_,ISA)=&jgtable;
#endif
