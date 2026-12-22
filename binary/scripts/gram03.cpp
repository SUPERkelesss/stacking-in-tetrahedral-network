// Fixed-point products used by check_tensor03.py. Row-contiguous inputs A and B^t.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <omp.h>
using namespace std;
using I=__int128_t;
using Z=int64_t;
constexpr Z Q=Z(1)<<44;
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

// Accepted arguments have at most 2^24 entries, each less than 4Q in magnitude.
// A sum of products therefore has magnitude less than 2^116.
EXPORT void qthreads(int n){omp_set_num_threads(n);}
EXPORT void qmul(int m,int k,int n,const Z *a,const Z *b,Z *c){
    assert(m>=1&&k>=1&&n>=1);
    assert(Z(m)*k<=1<<24&&Z(n)*k<=1<<24&&Z(m)*n<=1<<24);
    const bool par=Z(m)*n*k>=2000000;
    // For k small, consecutive columns of the second argument fit in cache.
    #pragma omp parallel for collapse(2) if(par) schedule(static)
    for(int i0=0;i0<m;i0+=24)for(int j0=0;j0<n;j0+=64){
        for(int i=i0;i<min(m,i0+24);i++)for(int j=j0;j<min(n,j0+64);j++){
            const Z *x=a+Z(i)*k,*y=b+Z(j)*k;
            I r=0;
            for(int t=0;t<k;t++)r+=I(x[t])*y[t];
            assert(-I(4)*Q*Q<r&&r<I(4)*Q*Q);
            c[Z(i)*n+j]=Z((r+Q/2)>>44);
        }
    }
}
EXPORT void qsquare(int n,const Z *x,uint64_t *s){
    assert(n>=1&&n<=1<<24);
    I r=0;
    for(int i=0;i<n;i++){
        assert(-4*Q<x[i]&&x[i]<4*Q);
        r+=I(x[i])*x[i];
    }
    s[0]=uint64_t(r);s[1]=uint64_t(r>>64);
}
EXPORT void qratio(int n,const Z *x,Z a,Z b,Z *y){
    assert(a>0&&a<=Q&&b>0&&b<=Q);
    for(int i=0;i<n;i++){
        assert(-4*Q<x[i]&&x[i]<4*Q);
        I t=I(x[i])*a/b;
        assert(-I(4)*Q<t&&t<I(4)*Q);
        y[i]=Z(t);
    }
}
