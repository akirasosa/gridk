/* Vector type and Boys functions. One translation unit per instruction set.
   AVX-512 keeps 16-entry tables in registers. Every other target uses GCC/Clang vector
   extensions with VL = 4 (AVX2) or 2 (NEON, SSE2) and short rows loaded per interval. */
#pragma once
#include <math.h>
#include "boys_tables.h"
#define INL static inline __attribute__((always_inline))
#ifdef __AVX512F__
#include <immintrin.h>
#define VL 8
typedef __m512d vd;
#define SET1(x) _mm512_set1_pd(x)
#define LD(p) _mm512_loadu_pd(p)
#define ST(p,v) _mm512_storeu_pd(p,v)
#define ZERO _mm512_setzero_pd()
/* exp(-t), t >= 0: 16-entry table in two registers, degree-6 remainder */
INL vd expm(vd t){
 const vd k=_mm512_roundscale_pd(t*SET1(-23.083120654223414),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
 vd r=_mm512_fnmadd_pd(k,SET1(0x1.62e42fee00000p-5),-t);r=_mm512_fnmadd_pd(k,SET1(0x1.a39ef35793c76p-37),r);
 vd q=SET1(1./720);
 q=_mm512_fmadd_pd(q,r,SET1(1./120));q=_mm512_fmadd_pd(q,r,SET1(1./24));q=_mm512_fmadd_pd(q,r,SET1(1./6));
 q=_mm512_fmadd_pd(q,r,SET1(.5));q=_mm512_fmadd_pd(q,r,SET1(1.));q=_mm512_fmadd_pd(q,r,SET1(1.));
 const __m512i ki=_mm512_castpd_si512(_mm512_add_pd(k,SET1(0x1.8p52)));
 const vd m=_mm512_permutex2var_pd(_mm512_load_pd(exp16),ki,_mm512_load_pd(exp16+8));
 return _mm512_scalef_pd(q*m,k*SET1(.0625));}
/* F_L(t); *e = exp(-t), zero where the asymptotic form is used */
INL vd boystop(vd t,const int L,vd*e){
 const vd u=t*SET1(1/2.25);const __m512i ix=_mm512_cvttpd_epi64(u);
 const vd x=(u-_mm512_roundscale_pd(u,_MM_FROUND_TO_ZERO|_MM_FROUND_NO_EXC))*SET1(2.)-SET1(1.);
 #define CF(k) _mm512_permutex2var_pd(_mm512_load_pd(boys16[L][k]),ix,_mm512_load_pd(boys16[L][k]+8))
 vd f=CF(13);
 #pragma GCC unroll 16
 for(int k=12;k>=0;k--)f=_mm512_fmadd_pd(f,x,CF(k));
 #undef CF
 const __mmask8 far=_mm512_cmp_pd_mask(t,SET1(36.),_CMP_GE_OQ);
 if(L)*e=_mm512_maskz_mov_pd(~far,expm(t));
 if(far){const vd ti=SET1(.5)/t;vd as=_mm512_sqrt_pd(SET1(1.57079632679489661923)*ti);
  #pragma GCC unroll 14
  for(int m=0;m<L;m++)as=as*(SET1(2.*m+1)*ti);
  f=_mm512_mask_mov_pd(f,far,as);}
 return f;}
#else
#include <string.h>
#ifdef __AVX2__
#define VL 4
#else
#define VL 2
#endif
typedef double vd __attribute__((vector_size(VL*8)));
typedef long long vi __attribute__((vector_size(VL*8)));
typedef double vu __attribute__((vector_size(VL*8),aligned(8),may_alias));
INL vd SET1(double x){return x-(vd){0};}
INL vd LD(const double*p){return *(const vu*)p;}
INL void ST(double*p,vd v){*(vu*)p=v;}
#define ZERO ((vd){0})
INL vd boystop(vd t,const int L,vd*e){
 const vi far=t>=36.;const vd tc=(vd)(((vi)t&~far)|((vi)SET1(35.9)&far)); /* clamp so the table index stays valid */
 const vd u=tc*4.;vd x,ex,c[8];const double*r[VL];
 #pragma GCC unroll 4
 for(int i=0;i<VL;i++){const int j=(int)u[i];x[i]=j;ex[i]=expgrid[j];r[i]=boysrow[L][j];}
 x=(u-x)*2.-1.;
#if VL==4
 #pragma GCC unroll 2
 for(int h=0;h<2;h++){const vd a=LD(r[0]+4*h),b=LD(r[1]+4*h),p=LD(r[2]+4*h),q=LD(r[3]+4*h);
  const vd s0=__builtin_shufflevector(a,b,0,4,2,6),s1=__builtin_shufflevector(a,b,1,5,3,7),s2=__builtin_shufflevector(p,q,0,4,2,6),s3=__builtin_shufflevector(p,q,1,5,3,7);
  c[4*h]=__builtin_shufflevector(s0,s2,0,1,4,5);c[4*h+1]=__builtin_shufflevector(s1,s3,0,1,4,5);
  c[4*h+2]=__builtin_shufflevector(s0,s2,2,3,6,7);c[4*h+3]=__builtin_shufflevector(s1,s3,2,3,6,7);}
#else
 #pragma GCC unroll 4
 for(int h=0;h<4;h++){const vd a=LD(r[0]+2*h),b=LD(r[1]+2*h);c[2*h]=__builtin_shufflevector(a,b,0,2);c[2*h+1]=__builtin_shufflevector(a,b,1,3);}
#endif
 vd f=c[7];
 #pragma GCC unroll 8
 for(int k=6;k>=0;k--)f=f*x+c[k];
 if(L){const vd d=x*-.125;vd q=SET1(1./362880); /* exp(-t)=exp(-t0)exp(d) */
  q=q*d+1./40320;q=q*d+1./5040;q=q*d+1./720;q=q*d+1./120;q=q*d+1./24;q=q*d+1./6;q=q*d+.5;q=q*d+1.;q=q*d+1.;
  *e=(vd)((vi)(q*ex)&~far);}
 int any=0;
 #pragma GCC unroll 4
 for(int i=0;i<VL;i++)any|=far[i]!=0;
 if(any){const vd ti=.5/t;vd as=1.57079632679489661923*ti;
  #pragma GCC unroll 4
  for(int i=0;i<VL;i++)as[i]=sqrt(as[i]);
  #pragma GCC unroll 14
  for(int m=0;m<L;m++)as=as*((2.*m+1)*ti);
  f=(vd)(((vi)f&~far)|((vi)as&far));}
 return f;}
#endif
INL double HSUM(vd v){double s=0,x[VL];ST(x,v);for(int i=0;i<VL;i++)s+=x[i];return s;}
INL vd VSQRT(vd v){
#ifdef __AVX512F__
 return _mm512_sqrt_pd(v);
#else
 #pragma GCC unroll 4
 for(int i=0;i<VL;i++)v[i]=sqrt(v[i]);
 return v;
#endif
}
/* B[m] = pr F_m(t), m = 0..L, by downward recurrence */
INL void boys(const int L,vd t,vd pr,vd*B){
 vd e=ZERO,f=boystop(t,L,&e);const vd t2=t+t;B[L]=f*pr;
 #pragma GCC unroll 14
 for(int m=L-1;m>=0;m--){f=(t2*f+e)*SET1(1./(2*m+1));B[m]=f*pr;}}
