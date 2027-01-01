// Usage: ./digit models/<primary>.dat < images.u8
// Concatenate any number of raw 28x28 byte images. A trusted export is required.
#include "primary.hpp"
#include <cstdio>
int main(int argc,char** argv){
    if(argc!=2){std::fprintf(stderr,"usage: digit %s < images.u8\n",model_file); return 2;}
    std::FILE* f=std::fopen(argv[1],"rb");
    alignas(32) Byte blob[model_bytes];
    if(!f || std::fread(blob,1,sizeof blob,f)!=sizeof blob || std::fgetc(f)!=EOF){
        std::fprintf(stderr,"expected %d bytes of model data\n",model_bytes);
        return 2;
    }
    std::fclose(f);
    Byte x[784];
    while(auto n=std::fread(x,1,sizeof x,stdin)){
        if(n!=sizeof x){std::fprintf(stderr,"incomplete image\n");return 2;}
        std::printf("%d\n",digit(x,blob));
    }
    return std::ferror(stdin)?2:0;
}
