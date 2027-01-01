// BN and pixel scaling folded at export. Contiguous output channels in convolutions.
#pragma once
#include "digit.hpp"
INLINE void reduce_image(const Byte* x,float* z){
    for(int i=0;i<14;i++) for(int j=0;j<14;j++){
        auto p=x+56*i+2*j;
        z[i*14+j]=p[0]+p[1]+p[28]+p[29];
    }
}

template<int H,int W,int Hidden,bool Quant=false>
INLINE int network(const Byte* x,const void* model){
    constexpr int D=(H==0?784:(H==1?196:H*W*8));
    float z[D],h[Hidden],s[10];
    if constexpr(H==0) std::copy_n(x,784,z);
    else if constexpr(H==1) reduce_image(x,z);
    else if constexpr(Quant) quant_descriptor<H,W>(x,z,static_cast<const Byte*>(model)+4*((D+1)*Hidden+(Hidden+1)*10));
    else descriptor<H,W>(x,z);
    auto w=dense<D,Hidden,true>(z,static_cast<const float*>(model),h);
    dense<Hidden,10>(h,w,s);
    return winner(s);
}

// Conv, optional max pooling and ReLU. Don't compute outputs pooling discards.
template<int S,int I,int O,int K,int Step,int Pool,class T>
INLINE const float* conv(const T* x,const float* w,float* out){
    constexpr int Z=((S-K)/Step+1)/Pool;
    for(int y=0;y<Z;y++) for(int j=0;j<Z;j++){
        float best[O]={};
        for(int a=0;a<Pool;a++) for(int b=0;b<Pool;b++){
            float v[O];
            std::copy_n(w+K*K*I*O,O,v);
            for(int r=0;r<K;r++) for(int k=0;k<K*I;k++){
                float f=x[(((y*Pool+a)*Step+r)*S+(j*Pool+b)*Step)*I+k];
                for(int t=0;t<O;t++) v[t]+=f*w[(r*K*I+k)*O+t];
            }
            for(int t=0;t<O;t++) best[t]=max(best[t],v[t]);
        }
        std::copy_n(best,O,out+(y*Z+j)*O);
    }
    return w+(K*K*I+1)*O;
}
template<int Mode,int C>
INLINE int convolutional(const Byte* x,const void* model){
    auto w=static_cast<const float*>(model);
    float s[10];
    if constexpr(Mode==0){
        float u[196],a[6*6*8],b[2*2*C];
        reduce_image(x,u);
        w=conv<14,1,8,3,2,1>(u,w,a);
        w=conv<6,8,C,3,2,1>(a,w,b);
        dense<4*C,10>(b,w,s);
    }else if constexpr(Mode==1){
        float a[6*6*8],b[4*4*C];
        w=conv<28,1,8,4,2,2>(x,w,a);
        w=conv<6,8,C,3,1,1>(a,w,b);
        dense<16*C,10>(b,w,s);
    }else{
        float a[13*13*8],b[5*5*C],h[32];
        w=conv<28,1,8,3,1,2>(x,w,a);
        w=conv<13,8,C,3,1,2>(a,w,b);
        w=dense<25*C,32,true>(b,w,h);
        dense<32,10>(h,w,s);
    }
    return winner(s);
}
