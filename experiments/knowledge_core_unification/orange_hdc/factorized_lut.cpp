#include <cstdint>
#include <cstddef>
#include <limits>
#include <vector>
extern "C" int fb_scores(const int32_t* t,const uint8_t* b0,const uint8_t* b1,const uint8_t* b2,int rank,int d0,int d1,int d2,int v,int32_t* out){
 if(!t||!b0||!out||rank<1||rank>3||v<=0||v>65536||d0<=0||d0%8||d1<=0||d2<=0||(rank>=2&&(!b1||d1%8))||(rank==3&&(!b2||d2%8))||(rank==1&&(d1!=1||d2!=1))||(rank==2&&d2!=1)) return -1;
 int64_t D=(int64_t)d0*d1*d2;if(D>65536)return -2;
 int64_t maxabs=0;for(int64_t i=0;i<D;i++){int64_t a=t[i];if(a<0)a=-a;if(a>maxabs)maxabs=a;}
 if(D*maxabs>=std::numeric_limits<int32_t>::max())return -3;
 const int rest=d1*d2;const int blocks=d0/8;
 try {
  std::vector<int32_t> lut((size_t)blocks*256*rest), tmp(rest), partial(d2);
  for(int b=0;b<blocks;b++){
   int32_t* base=lut.data()+(size_t)b*256*rest;
   for(int i=0;i<rest;i++){int32_t q=0;for(int k=0;k<8;k++)q-=t[(b*8+k)*rest+i];base[i]=q;}
   for(int mask=1;mask<256;mask++){
    int prev=mask&(mask-1),k=__builtin_ctz((unsigned int)mask);const int32_t* x=base+(size_t)prev*rest;int32_t* y=base+(size_t)mask*rest;
    for(int i=0;i<rest;i++)y[i]=x[i]+2*t[(b*8+k)*rest+i];
   }
  }
  for(int c=0;c<v;c++){
   if(rank==1){int32_t z=0;for(int b=0;b<blocks;b++)z+=lut[(size_t)b*256+b0[(size_t)c*blocks+b]];out[c]=z;continue;}
   for(int i=0;i<rest;i++)tmp[i]=0;
   for(int b=0;b<blocks;b++){const int32_t* row=lut.data()+((size_t)b*256+b0[(size_t)c*blocks+b])*rest;for(int i=0;i<rest;i++)tmp[i]+=row[i];}
   if(rank==2){int32_t z=0;for(int j=0;j<d1;j++){int s=(b1[(size_t)c*(d1/8)+j/8]>>(j%8))&1;z+=s?tmp[j]:-tmp[j];}out[c]=z;continue;}
   for(int k=0;k<d2;k++)partial[k]=0;
   for(int j=0;j<d1;j++){int sign=(b1[(size_t)c*(d1/8)+j/8]>>(j%8))&1;const int32_t* row=tmp.data()+j*d2;for(int k=0;k<d2;k++)partial[k]+=sign?row[k]:-row[k];}
   int32_t z=0;for(int k=0;k<d2;k++){int s=(b2[(size_t)c*(d2/8)+k/8]>>(k%8))&1;z+=s?partial[k]:-partial[k];}out[c]=z;
  }
 }catch(...){return -4;}
 return 0;
}
