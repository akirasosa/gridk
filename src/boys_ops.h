/* Boys functions of each operator, and of the density-fitting integrals. */
#pragma once
INL void boys_lr(const int L,vd r2,const prim*q,vd*B){
 const vd w=SET1(q->th2);boys(L,SET1(q->p*q->th2)*r2,SET1(q->plr),B);vd s=w;
 #pragma GCC unroll 10
 for(int m=1;m<=L;m++){B[m]=B[m]*s;s=s*w;}}
INL void boys_mix(const int L,vd r2,const prim*q,vd*B){
 vd C[2*LMAX+2];boys_lr(L,r2,q,C);boys(L,SET1(q->p)*r2,SET1(q->pref),B);
 #pragma GCC unroll 10
 for(int m=0;m<=L;m++)B[m]=B[m]+C[m];}
/* B[m] = (-2a)^m F_m(a r2) / (p sqrt(p+q)), a = pq/(p+q) */
INL void boys_j(const int L,vd p,vd q,vd r2,vd*B){
 const vd s=SET1(1.)/(p+q),a=p*q*s;boys(L,a*r2,VSQRT(s)/p,B);const vd b=SET1(-2.)*a;vd c=b;
 #pragma GCC unroll 14
 for(int m=1;m<=L;m++){B[m]=B[m]*c;c=c*b;}}
