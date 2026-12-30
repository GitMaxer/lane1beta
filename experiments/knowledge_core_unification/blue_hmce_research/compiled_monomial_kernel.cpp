// R17 local frozen sparse monomial DAG and conservative source-only FP guard.
#include <array>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
extern "C" int r17_evaluate(
 int batch, const double* primitives, int nops, const int32_t* ops,
 int nfeat,const int32_t* feat_indices,const int32_t* feat_slots,
 const int32_t* row_offsets,const int32_t* wslots,const double* weights,
 const double* bounds,int has_threshold,double threshold,int force_features,
 double* scores,int32_t* status,double* full_features){
 if(batch<0||nops<0||nops>220||nfeat<0||nfeat>193)return -1;
 double maxbound=0.;for(int i=0;i<8;i++)maxbound=std::max(maxbound,bounds[i]);
 for(int b=0;b<batch;b++){
  std::array<double,256> v{};const double* src=primitives+18*b;double* out=scores+8*b;bool valid=true;
  for(int j=0;j<18;j++){v[j]=src[j];if(!std::isfinite(v[j])||std::fabs(v[j])>1.)valid=false;}
  if(!valid){status[b]=2;std::fill(out,out+8,0.);continue;}
  for(int j=0;j<nops;j++){
   int o=ops[3*j],a=ops[3*j+1],c=ops[3*j+2];v[o]=v[a]*v[c];
  }
  for(int j=0;j<nfeat;j++){double x=v[feat_slots[j]];if(!std::isfinite(x)||std::fabs(x)>1.)valid=false;}
  if(!valid){status[b]=2;std::fill(out,out+8,0.);continue;}
  bool near=false;double minabs=1e300;
  for(int i=0;i<8;i++){
   double sum=0.;for(int j=row_offsets[i];j<row_offsets[i+1];j++)sum+=weights[j]*v[wslots[j]];out[i]=sum;double ab=std::fabs(sum);minabs=std::min(minabs,ab);
   if(ab<=bounds[i]||std::fabs(ab-1e-8)<=bounds[i])near=true;
  }
  if(has_threshold&&std::fabs(minabs-threshold)<=maxbound)near=true;
  status[b]=near?1:0;
  if(near||force_features){double* f=full_features+193*b;std::fill(f,f+193,0.);for(int j=0;j<nfeat;j++)f[feat_indices[j]]=v[feat_slots[j]];}
 }
 return 0;
}
