/* simd.h in single precision: the same names with twice the vector length. The kernels for K and its forces
   are compiled with it for contributions so small that the rounding error does not matter. */
#pragma once
#include <math.h>
#include "boys_tables32.h"
#define INL static inline __attribute__((always_inline))
#define real float
#define prim prim32
#define kfun kfun32
#define ktab ktab32
#define gfun gfun32
#define gtab gtab32
#ifdef __AVX512F__
#include <immintrin.h>
#define VL 16
typedef __m512 vd;
#define SET1(x) _mm512_set1_ps((float)(x))
#define LD(p) _mm512_loadu_ps(p)
#define ST(p,v) _mm512_storeu_ps(p,v)
#define ZERO _mm512_setzero_ps()
/* exp(-t), t >= 0: 16-entry table in one register, degree-3 remainder */
INL vd expm(vd t){
 const vd k=_mm512_roundscale_ps(t*SET1(-23.083120654223414),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
 vd r=_mm512_fnmadd_ps(k,SET1(0x1.62e400p-5),-t);r=_mm512_fnmadd_ps(k,SET1(0x1.7f7d1cf79abcap-24),r);
 vd q=SET1(1./6);q=_mm512_fmadd_ps(q,r,SET1(.5));q=_mm512_fmadd_ps(q,r,SET1(1.));q=_mm512_fmadd_ps(q,r,SET1(1.));
 return _mm512_scalef_ps(q*_mm512_permutexvar_ps(_mm512_cvtps_epi32(k),_mm512_load_ps(exp16)),k*SET1(.0625));}
/* F_L(t); *e = exp(-t), zero where the asymptotic form is used */
INL vd boystop(vd t,const int L,vd*e){
 const vd u=_mm512_roundscale_ps(t*SET1(1/1.125),_MM_FROUND_TO_ZERO|_MM_FROUND_NO_EXC);const __m512i ix=_mm512_cvttps_epi32(u);
 const vd x=_mm512_fnmadd_ps(u,SET1(1.125),t)*SET1(2/1.125)-SET1(1.); /* the difference is exact */
 #define CF(k) _mm512_permutex2var_ps(_mm512_load_ps(boys32[L][k]),ix,_mm512_load_ps(boys32[L][k]+16))
 vd f=CF(6);
 #pragma GCC unroll 8
 for(int k=5;k>=1;k--)f=_mm512_fmadd_ps(f,x,CF(k));
 /* The constant in two parts: its rounding error would have one sign over a wide interval, and add up. */
 f=_mm512_fmadd_ps(f,x,CF(7))+CF(0);
 #undef CF
 const __mmask16 far=_mm512_cmp_ps_mask(t,SET1(36.),_CMP_GE_OQ);
 if(L)*e=_mm512_maskz_mov_ps(~far,expm(t));
 if(far){const vd ti=SET1(.5)/t;vd as=_mm512_sqrt_ps(ti)*SET1(1.25331413731550025121); /* sqrt(pi/2), which rounds better than pi/2 */
  #pragma GCC unroll 14
  for(int m=0;m<L;m++)as=as*(SET1(2.*m+1)*ti);
  f=_mm512_mask_mov_ps(f,far,as);}
 return f;}
INL float HSUM(vd v){return _mm512_reduce_add_ps(v);}
#else
#ifdef __AVX2__
#include <immintrin.h>
#define VL 8
#else
#define VL 4
#endif
typedef float vd __attribute__((vector_size(VL*4)));
typedef int vi __attribute__((vector_size(VL*4)));
#ifdef __clang__
#define SHUF __builtin_shufflevector
#else /* GCC has __builtin_shufflevector only from version 12 */
#define SHUF(a,b,...) __builtin_shuffle(a,b,(vi){__VA_ARGS__})
#endif
typedef float vu __attribute__((vector_size(VL*4),aligned(4),may_alias));
INL vd SET1(float x){return x-(vd){0};}
INL vd LD(const float*p){return *(const vu*)p;}
INL void ST(float*p,vd v){*(vu*)p=v;}
#define ZERO ((vd){0})
#if VL==8
/* exp(-t), t >= 0 */
INL vd expm(vd t){
 const vd k=_mm256_round_ps(t*SET1(-1.44269504088896340736f),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
 const vd r=_mm256_fnmadd_ps(k,SET1(1.428606820e-6f),_mm256_fnmadd_ps(k,SET1(0x1.62e4p-1f),-t));
 vd q=SET1(1.f/720);
 q=_mm256_fmadd_ps(q,r,SET1(1.f/120));q=_mm256_fmadd_ps(q,r,SET1(1.f/24));q=_mm256_fmadd_ps(q,r,SET1(1.f/6));
 q=_mm256_fmadd_ps(q,r,SET1(.5f));q=_mm256_fmadd_ps(q,r,SET1(1.f));q=_mm256_fmadd_ps(q,r,SET1(1.f));
 return (vd)_mm256_add_epi32((__m256i)q,_mm256_slli_epi32(_mm256_cvtps_epi32(k),23));}
/* F_L(t) from rows of 4 coefficients for intervals of 1/8 */
INL vd boystop(vd t,const int L,vd*e){
 const vd far=_mm256_cmp_ps(t,SET1(36.f),_CMP_GE_OQ),tc=_mm256_min_ps(t,SET1(0x1.1ffffep5f)); /* clamp so the table index stays valid */
 const vd u=tc*SET1(8.f);const __m256i ix=_mm256_cvttps_epi32(u);
 const vd x=(u-_mm256_cvtepi32_ps(ix))*SET1(2.f)-SET1(1.f);
 int j[8] __attribute__((aligned(32)));_mm256_store_si256((__m256i*)j,ix);
 #define ROWS(i) _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(boysrow[L][j[i]])),_mm_load_ps(boysrow[L][j[i+4]]),1)
 const vd a=ROWS(0),b=ROWS(1),p=ROWS(2),q=ROWS(3);
 #undef ROWS
 const vd s0=_mm256_unpacklo_ps(a,b),s1=_mm256_unpackhi_ps(a,b),s2=_mm256_unpacklo_ps(p,q),s3=_mm256_unpackhi_ps(p,q);
 const vd c0=_mm256_shuffle_ps(s0,s2,0x44),c1=_mm256_shuffle_ps(s0,s2,0xee),c2=_mm256_shuffle_ps(s1,s3,0x44),c3=_mm256_shuffle_ps(s1,s3,0xee);
 vd f=_mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(c3,x,c2),x,c1),x,c0);
 if(L)*e=_mm256_andnot_ps(far,expm(tc));
 if(_mm256_movemask_ps(far)){const vd ti=SET1(.5f)/t;vd as=_mm256_sqrt_ps(ti)*SET1(1.25331413731550025121f);
  #pragma GCC unroll 14
  for(int m=0;m<L;m++)as=as*(SET1(2*m+1)*ti);
  f=_mm256_blendv_ps(f,as,far);}
 return f;}
#else
/* The same with vector extensions */
INL vd boystop(vd t,const int L,vd*e){
 const vi far=t>=SET1(36.f);const vd tc=(vd)(((vi)t&~far)|((vi)SET1(35.9f)&far)); /* clamp so the table index stays valid */
 const vd u=tc*SET1(8.f);vd x,ex;const float*r[VL];
 #pragma GCC unroll 4
 for(int i=0;i<VL;i++){const int j=(int)u[i];x[i]=j;ex[i]=expgrid[j];r[i]=boysrow[L][j];}
 x=(u-x)*SET1(2.f)-SET1(1.f);
 const vd a=LD(r[0]),b=LD(r[1]),p=LD(r[2]),q=LD(r[3]);
 const vd s0=SHUF(a,b,0,4,1,5),s1=SHUF(a,b,2,6,3,7),s2=SHUF(p,q,0,4,1,5),s3=SHUF(p,q,2,6,3,7);
 const vd c0=SHUF(s0,s2,0,1,4,5),c1=SHUF(s0,s2,2,3,6,7),c2=SHUF(s1,s3,0,1,4,5),c3=SHUF(s1,s3,2,3,6,7);
 vd f=((c3*x+c2)*x+c1)*x+c0;
 if(L){const vd d=x*SET1(-.0625f); /* exp(-t)=exp(-t0)exp(d) */
  const vd g=(((SET1(1.f/24)*d+SET1(1.f/6))*d+SET1(.5f))*d+SET1(1.f))*d+SET1(1.f);
  *e=(vd)((vi)(g*ex)&~far);}
 int any=0;
 #pragma GCC unroll 4
 for(int i=0;i<VL;i++)any|=far[i];
 if(any){const vd ti=SET1(.5f)/t;vd as=ti;
  #pragma GCC unroll 4
  for(int i=0;i<VL;i++)as[i]=sqrtf(as[i]);
  as=as*SET1(1.25331413731550025121f);
  #pragma GCC unroll 14
  for(int m=0;m<L;m++)as=as*(SET1(2*m+1)*ti);
  f=(vd)(((vi)f&~far)|((vi)as&far));}
 return f;}
#endif
INL float HSUM(vd v){float s=0,x[VL];ST(x,v);for(int i=0;i<VL;i++)s+=x[i];return s;}
#endif
