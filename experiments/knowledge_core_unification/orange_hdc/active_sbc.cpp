#include <cstddef>
#include <cstdint>
template<typename Score> static void dec(Score* scores,const int32_t* keys,const int32_t* offsets,const int32_t* pointers,const int32_t* removed,size_t nk,size_t vocab,size_t blocks,size_t width,size_t nr){
 for(size_t k=0;k<nk;++k){Score* row=scores+k*vocab;const int32_t* key=keys+k*blocks;
  for(size_t r=0;r<nr;++r){const int32_t* rem=removed+r*blocks;
   for(size_t b=0;b<blocks;++b){int32_t want=rem[b]-key[b];if(want<0)want+=static_cast<int32_t>(width);const int32_t* off=offsets+b*(width+1);const int32_t* pid=pointers+b*vocab;
    for(int32_t v=off[want];v<off[want+1];++v)--row[pid[v]];
   }
  }
 }
}
extern "C" void lane_sbc_active32(int32_t* s,const int32_t* k,const int32_t* o,const int32_t* p,const int32_t* r,size_t a,size_t b,size_t c,size_t d,size_t e){dec(s,k,o,p,r,a,b,c,d,e);}
extern "C" void lane_sbc_active64(int64_t* s,const int32_t* k,const int32_t* o,const int32_t* p,const int32_t* r,size_t a,size_t b,size_t c,size_t d,size_t e){dec(s,k,o,p,r,a,b,c,d,e);}
