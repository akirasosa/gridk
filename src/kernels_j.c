/* Compiled once per instruction set with -DISA=<name>. */
#include "gridk.h"
#include "simd.h"
#define CAT_(a,b) a##b
#define CAT(a,b) CAT_(a,b)
#define KN(n) j##n
/* B[m] = (-2a)^m F_m(a r2) / (p sqrt(p+q)), a = pq/(p+q) */
INL void boys_j(const int L,vd p,vd q,vd r2,vd*B){
 const vd s=SET1(1.)/(p+q),a=p*q*s;boys(L,a*r2,VSQRT(s)/p,B);const vd b=SET1(-2.)*a;vd c=b;
 #pragma GCC unroll 14
 for(int m=1;m<=L;m++){B[m]=B[m]*c;c=c*b;}}
#define BOYSJ boys_j
#include "kernels_j.inc"
const jtab*const CAT(gridk_jtable_,ISA)=&jtable;
