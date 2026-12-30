#include <cstdint>
#include <vector>
extern "C" int walsh_scores(const int32_t* t,const uint8_t* masks,int d,int vocab,int32_t* out) {
 if(!t||!masks||!out||d<8||d>16384||(d&(d-1))||vocab<2||vocab>65536)return -1;
 for(int j=0;j<d;++j)if(t[j] < -32768 || t[j] > 32768)return -2;
 std::vector<int32_t> x(d);
 for(int start=0;start<vocab;start+=d){
  const uint8_t* m=masks+(start/d)*(d/8);
  for(int j=0;j<d;++j)x[j]=((m[j>>3]>>(j&7))&1)?t[j]:-t[j];
  for(int h=1;h<d;h*=2)for(int j=0;j<d;j+=2*h)for(int k=0;k<h;++k){const int32_t a=x[j+k],b=x[j+k+h];x[j+k]=a+b;x[j+k+h]=a-b;}
  for(int j=0;j<d&&start+j<vocab;++j)out[start+j]=x[j];
 }
 return 0;
}
