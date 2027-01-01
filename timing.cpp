#include <cstdint>
#include <ctime>
using Byte=std::uint8_t;
using Predict=int(*)(const Byte*,const void*);
inline std::uint64_t ns(){
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW,&t);
    return std::uint64_t(t.tv_sec)*1000000000+t.tv_nsec;
}
// One call per image. Time measurement includes the indirect call and clock reads.
extern "C" void run(Predict fn,int n,const Byte* x,const void* data,Byte* labels,std::uint32_t* dt){
    for(int j=0;j<n;j++){
        auto t=dt?ns():0;
        labels[j]=fn(x+784*j,data);
        if(dt) dt[j]=ns()-t;
    }
}
