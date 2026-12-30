#include <cstddef>
#include <cstdint>
#if defined(_MSC_VER)
#include <intrin.h>
static unsigned pc(uint64_t a) { return static_cast<unsigned>(__popcnt64(a)); }
#else
static unsigned pc(uint64_t a) { return static_cast<unsigned>(__builtin_popcountll(a)); }
#endif
extern "C" void lane_q4_scores(const uint64_t* book_u,const uint64_t* book_v,
 const uint64_t* planes_u,const uint64_t* planes_v,const int64_t* weights_u,const int64_t* weights_v,
 size_t n,size_t words,size_t nu,size_t nv,int64_t sum_half,int64_t* output) {
 for(size_t row=0;row<n;++row) {
  const uint64_t* u=book_u+row*words;const uint64_t* v=book_v+row*words;
  int64_t score=-sum_half;
  for(size_t t=0;t<nu;++t){uint64_t c=0;const uint64_t* p=planes_u+t*words;for(size_t w=0;w<words;++w)c+=pc(u[w]&p[w]);score+=weights_u[t]*static_cast<int64_t>(c);}
  for(size_t t=0;t<nv;++t){uint64_t c=0;const uint64_t* p=planes_v+t*words;for(size_t w=0;w<words;++w)c+=pc(v[w]&p[w]);score+=weights_v[t]*static_cast<int64_t>(c);}
  output[row]=score;
 }
}
