/* Compiled once per instruction set with -DISA=<name>. */
#include "gridk.h"
#include "simd.h"
#include "boys_ops.h"
#define CAT_(a,b) a##b
#define CAT(a,b) CAT_(a,b)
#define KN(n) j##n
#define BOYSJ boys_j
#include "kernels_j.inc"
const jtab*const CAT(gridk_jtable_,ISA)=&jtable;
