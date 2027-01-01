// All weights and indices are in the supplied packed file. No heap or runtime imports.
#pragma once
#include "stroke.hpp"
#include <type_traits>
template<class T> INLINE int winner(const T* s){
    int k=0;
    for(int j=1;j<10;j++) if(s[j]>s[k]) k=j;
    return k;
}
template<int D,int M,bool Relu=false>
INLINE const float* dense(const float* x,const float* w,float* out){
    for(int j=0;j<M;++j){
        float a=w[D*M+j];
        for(int i=0;i<D;++i) a+=x[i]*w[j*D+i];
        out[j]=Relu?max(a,0.f):a;
    }
    return w+(D+1)*M;
}

// With M=9 all logits have had the last logit subtracted at export.
template<int H,int W,int P,int Tilt=0,int M=9>
INLINE int shared(const Byte* x,const void* model){
    constexpr int D=H*W*8;
    const float* w=static_cast<const float*>(model);
    using Index=std::conditional_t<(D<=256),Byte,std::uint16_t>;
    const auto* idx=reinterpret_cast<const Index*>(w+M*(D+P+1));
    float z[D+P],s[10]={};
    descriptor<H,W,Tilt>(x,z);
    for(int k=0;k<P;k++) z[D+k]=z[idx[k*2]]*z[idx[k*2+1]];
    dense<D+P,M>(z,w,s);
    return winner(s);
}

// Separate pair lists give each class an independent quadratic form.
template<int H,int W,int P,int Tilt=0>
INLINE int separate(const Byte* x,const void* model){
    constexpr int D=H*W*8;
    const float* w=static_cast<const float*>(model);
    const auto* idx=reinterpret_cast<const Byte*>(w+10*(D+P+1));
    float z[D],s[10];
    descriptor<H,W,Tilt>(x,z);
    w=dense<D,10>(z,w,s);
    for(int j=0;j<10;++j){
        float a=s[j];
        for(int i=j*P;i<(j+1)*P;i++) a+=z[idx[2*i]]*z[idx[2*i+1]]*w[i];
        s[j]=a;
    }
    return winner(s);
}

template<int H,int W,class T>
INLINE void quant_descriptor(const Byte* x,T* z,const Byte* root){
    constexpr int D=H*W*8;
    int bins[D];
    histogram<H,W,false>(x,bins);
    for(int i=0;i<D;i+=8){
        int den=4096;
        for(int k=0;k<8;k++) den+=bins[i+k];
        int f=(1<<30)/den;
        for(int k=0;k<8;k++) z[i+k]=root[(bins[i+k]*f+(1<<18))>>19];
    }
}

// Fixed point. 2048-byte rounded Hellinger table, int8 weights, int32 scores.
template<int H,int W,int P>
INLINE int integer_digit(const Byte* x,const void* model){
    constexpr int D=H*W*8;
    const auto* b=static_cast<const std::int32_t*>(model);
    const auto* w=reinterpret_cast<const std::int8_t*>(b+10);
    const auto* idx=reinterpret_cast<const Byte*>(w+9*(D+P));
    const auto* root=idx+2*P;
    int s[10]={};
    Short z[D+P];
    quant_descriptor<H,W>(x,z,root);
    for(int k=0;k<P;++k) z[D+k]=z[idx[k*2]]*z[idx[k*2+1]];
    for(int j=0;j<9;++j){
        int a=0;
        for(int k=0;k<D;k++) a+=z[k]*w[k];
        a=b[j]+a*b[9];
        for(int k=D;k<D+P;k++) a+=z[k]*w[k];
        s[j]=a;
        w+=D+P;
    }
    return winner(s);
}
