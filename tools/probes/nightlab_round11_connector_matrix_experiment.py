import torch, time, statistics, random

def old(w,ci,R,C,S):
 d=torch.zeros(R*S,C*S,dtype=w.dtype)
 rows=(torch.arange(R)[:,None,None,None]*S+torch.arange(S)[None,None,None,:]).expand_as(w)
 cols=(ci[:,:,None,None]*S+torch.arange(S)[None,None,:,None]).expand_as(w)
 d.index_put_((rows.reshape(-1),cols.reshape(-1)),w.reshape(-1),accumulate=True);return d

def new(w,ci,R,C,S):
 d=torch.zeros(R*S,C*S,dtype=w.dtype)
 src=w.permute(0,3,1,2)
 d.view(R,S,C,S).scatter_add_(2,ci[:,None,:,None].expand_as(src),src);return d
for nt in (1,2):
 torch.set_num_threads(nt)
 for dtype in (torch.float32,torch.float64,torch.float16,torch.bfloat16):
  for R,C,S,k in [(2,2,32,2),(4,4,32,4),(16,16,32,12),(32,32,32,24),(3,7,8,7)]:
   g=torch.Generator().manual_seed(R+C+S+k)
   w=torch.randn(R,k,S,S,generator=g).to(dtype);ci=torch.randint(C,(R,k),generator=g)
   # adversarial cancellation, zero sign and repeated indexes
   w[0,0,0,0]=-0.;w[0,1,0,0]=0.;ci[0,1]=ci[0,0]
   a,b=old(w,ci,R,C,S),new(w,ci,R,C,S)
   print(nt,str(dtype),R,C,S,k,'exact',torch.equal(a.view(torch.uint8),b.view(torch.uint8)), 'max',float((a-b).abs().max()),flush=True)
   if dtype==torch.float32 and R>=16:
    for _ in range(3):old(w,ci,R,C,S);new(w,ci,R,C,S)
    t=[[],[]]
    for i in range(8):
     for m in ((0,1) if i%2==0 else (1,0)):
      st=time.perf_counter();
      for _ in range(10):(old,new)[m](w,ci,R,C,S)
      t[m].append((time.perf_counter()-st)/10)
    print('timing', [statistics.median(v)*1e3 for v in t], 'speedup',statistics.median(t[0])/statistics.median(t[1]),flush=True)
