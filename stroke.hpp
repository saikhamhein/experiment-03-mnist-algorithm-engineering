// Portable C++17. No trained filters. The fast path evaluates independent sites
// in 16-bit lanes, then reduces into 32-bit lanes before the second pooling pass.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#if defined(__AVX2__) && !defined(PORTABLE)
#include <immintrin.h>
#define AVX_STROKE
#endif
#if defined(__GNUC__)
#define INLINE inline __attribute__((always_inline))
#else
#define INLINE inline
#endif
using Byte = std::uint8_t;
using Short = std::int16_t;
using std::max;
using std::min;

template<int Strength>
INLINE void slant(const Byte* x, Short* buf){
    int cross=0, mass=4;
    for(int i=2;i<26;i+=2){
        int n=0,m=0;
        for(int j=2;j<26;j+=2){
            int a=x[28*i+j];
            n+=a; m+=a*(2*j-27);
        }
        cross+=m*(2*i-27);
        mass+=n*((2*i-27)*(2*i-27));
    }
    // Exact nearest 1/32 pixel. Use integer floor division for negative shifts.
    for(int i=1;i<=26;++i){
        long long num=1LL*Strength*cross*(2*i-27);
        // floor(num / mass + 1/2) via a positive offset; clamp follows.
        int dx=int((2LL*num+513LL*mass)/(2LL*mass))-256;
        dx=std::clamp(dx,-8*std::abs(2*i-27),8*std::abs(2*i-27));
        int j0=(dx+256)/32-8, w=dx-32*j0;
        Byte row[64]={};
        std::memcpy(row+12,x+28*i,28);
        const Byte* src=row+12+j0;
        for(int j=3;j<=24;++j) buf[i*32+j]=src[j]*(32-w)+src[j+1]*w;
    }
}

// For W=4 only columns 3..24 are needed. The input is never read past 784.
template<int H,int W,int Tilt>
INLINE void histogram(const Byte* x,int* bins) {
    static_assert(!Tilt || W==4);
    Short warped[Tilt?28*32:1]={};
    if constexpr(Tilt) slant<Tilt>(x,warped);
    constexpr int L=5-W;
#ifdef AVX_STROKE
    using V=__m256i;
    V part[14][8];
    const V zero=_mm256_setzero_si256();
    for(int c=0;c<8;c++) part[0][c]=part[13][c]=zero;
    for(int r=1;r<=12;r++){
        V u,v;
        constexpr int start=1+2*L;
        if constexpr(Tilt){
            const Short* p=warped+(2*r-1)*32+start;
            auto even=[](const Short* p){
                return _mm256_madd_epi16(_mm256_loadu_si256((const V*)p),_mm256_set1_epi32(1));
            };
            auto site=[&](const Short* p){
                V a=even(p),b=even(p+16);
                return _mm256_permute4x64_epi64(_mm256_packs_epi32(a,b),0xd8);
            };
            u=_mm256_sub_epi16(_mm256_add_epi16(site(p+35),site(p+67)),_mm256_add_epi16(site(p+32),site(p+64)));
            v=_mm256_sub_epi16(_mm256_add_epi16(site(p+97),site(p+98)),_mm256_add_epi16(site(p+1),site(p+2)));
        } else {
            const Byte* p=x+(2*r-1)*28+start;
            auto site=[](const Byte* p){
                return _mm256_and_si256(_mm256_loadu_si256((const V*)p),_mm256_set1_epi16(255));
            };
            auto pair=[](const Byte* p){
                return _mm256_maddubs_epi16(_mm256_loadu_si256((const V*)p),_mm256_set1_epi16(257));
            };
            u=_mm256_sub_epi16(_mm256_add_epi16(site(p+31),site(p+59)),_mm256_add_epi16(site(p+28),site(p+56)));
            v=_mm256_sub_epi16(pair(p+85),pair(p+1));
        }
        if constexpr(W==6){
            const V mask=_mm256_setr_epi16(0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,0,0,0);
            u=_mm256_and_si256(u,mask); v=_mm256_and_si256(v,mask);
        }
        V a=_mm256_max_epi16(u,zero), b=_mm256_max_epi16(v,zero);
        V c=_mm256_max_epi16(_mm256_sub_epi16(zero,u),zero);
        V d=_mm256_max_epi16(_mm256_sub_epi16(zero,v),zero);
        V ab=_mm256_min_epi16(a,b),bc=_mm256_min_epi16(b,c);
        V cd=_mm256_min_epi16(c,d),da=_mm256_min_epi16(d,a);
        auto vote=[&](int k,V val){
            // Split even and odd column sites, pair within adjacent cells.
            V e=_mm256_and_si256(val,_mm256_set1_epi32(65535)), o=_mm256_srli_epi32(val,16);
            const V shift=_mm256_setr_epi32(1,2,3,4,5,6,7,0);
            V mid=_mm256_add_epi32(o,_mm256_permutevar8x32_epi32(e,shift));
            V ends=_mm256_add_epi32(e,_mm256_permutevar8x32_epi32(o,shift));
            part[r][k]=_mm256_add_epi32(ends,_mm256_mullo_epi32(mid,_mm256_set1_epi32(3)));
        };
        vote(0,_mm256_sub_epi16(a,_mm256_add_epi16(ab,da))); vote(1,ab);
        vote(2,_mm256_sub_epi16(b,_mm256_add_epi16(ab,bc))); vote(3,bc);
        vote(4,_mm256_sub_epi16(c,_mm256_add_epi16(bc,cd))); vote(5,cd);
        vote(6,_mm256_sub_epi16(d,_mm256_add_epi16(cd,da))); vote(7,da);
    }
    for(int i=0;i<H;++i){
        alignas(32) int tmp[8][8];
        int r=6-H+2*i;
        for(int c=0;c<8;++c){
            V m=_mm256_add_epi32(part[r+1][c],part[r+2][c]);
            V e=_mm256_add_epi32(part[r][c],part[r+3][c]);
            _mm256_store_si256((V*)tmp[c],_mm256_add_epi32(e,_mm256_mullo_epi32(m,_mm256_set1_epi32(3))));
        }
        for(int j=0;j<W;++j) for(int c=0;c<8;c++) bins[(i*W+j)*8+c]=tmp[c][j];
    }
#else
    int part[14][W][8]={};
    for(int i=0;i<12;++i){
        int row[14][8]={};
        for(int j=max(0,L);j<min(12,12-L);++j){
            auto px=[&](int r,int c)->int {
                int y=2*i+1+r, col=2*j+1+c;
                if constexpr(Tilt) return warped[y*32+col];
                else return x[y*28+col];
            };
            int u=px(1,3)+px(2,3)-px(1,0)-px(2,0);
            int v=px(3,1)+px(3,2)-px(0,1)-px(0,2);
            int a=max(u,0), b=max(v,0), c=max(-u,0), d=max(-v,0);
            int ab=min(a,b),bc=min(b,c),cd=min(c,d),da=min(d,a);
            int h[]={a-ab-da,ab,b-ab-bc,bc,c-bc-cd,cd,d-cd-da,da};
            std::copy_n(h,8,row[j+1]);
        }
        for(int j=0;j<W;++j) for(int c=0;c<8;c++){
            int t=2*j+L+1;
            part[i+1][j][c]=row[t][c]+3*(row[t+1][c]+row[t+2][c])+row[t+3][c];
        }
    }
    for(int i=0;i<H;++i) for(int j=0;j<W;++j) for(int c=0;c<8;++c){
        int t=2*i+6-H;
        bins[(i*W+j)*8+c]=part[t][j][c]+3*(part[t+1][j][c]+part[t+2][j][c])+part[t+3][j][c];
    }
#endif
}

template<int H,int W,int Tilt=false>
INLINE void descriptor(const Byte* x,float* z){
    int bins[H*W*8];
    histogram<H,W,Tilt>(x,bins);
    for(int i=0;i<H*W*8;i+=8){
        int sum=Tilt?32*4096:4096;
        for(int c=0;c<8;c++) sum+=bins[i+c];
        for(int c=0;c<8;c++) z[i+c]=std::sqrt(float(bins[i+c])/sum);
    }
}
