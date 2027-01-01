"""Exact compact base + bounded absolute overlays for detached archived local-credit replay."""
import hashlib,struct,time,sys
import torch
from native_flat_scope import require,t_sha
from native_credit_ledger import validate_record,D,V
from transition_base_scores import compact,private_scores
from layered_projector import merge
from local_margin_credit import waterfill
def initial_columns(base,c):
    out=torch.zeros((D,len(c)),dtype=torch.float32);out[128:384]=base[:,c];return out
def fetch(base,c,v,ids):
    out=initial_columns(base,ids)
    if len(c) and len(ids):
      p=torch.searchsorted(c,ids);ok=(p<len(c))&(c[p.clamp_max(len(c)-1)]==ids)
      out[:,ok]=v[:,p[ok]]
    return out
def full_digest(base,c,v,slab=32):
    require(sys.byteorder=='little' and base.shape==(256,V)and base.dtype==torch.float32 and base.device.type=='cpu'and base.is_contiguous() and type(slab)is int and 1<=slab<=64,'exact fixed native tiled SHA profile')
    inner=hashlib.sha256()
    for lo in range(0,D,slab):
      hi=min(D,lo+slab);z=torch.zeros((hi-lo,V),dtype=torch.float32)
      a=max(lo,128);b=min(hi,384)
      if a<b:z[a-lo:b-lo]=base[a-128:b-128]
      z[:,c]=v[lo:hi]
      inner.update(memoryview(z.numpy()))
    raw=str(('torch.float32',(D,V))).encode('ascii')+b'\0'+inner.digest();h=hashlib.sha256(b'ziwago.trainer-handoff.data.v1\0');h.update(b't');h.update(struct.pack('>Q',len(raw)));h.update(raw);return h.hexdigest()
def recover(base,ledger,cap=4096,initial_snapshot=None,start_phase=0):
    require(type(cap)is int and 1<=cap<=4096,'bounded compact replay capacity')
    require(type(start_phase)is int and start_phase in(0,1) and ((initial_snapshot is None)==(start_phase==0))and ledger.lessons[0].phase==start_phase,'exact replay start phase')
    c=torch.empty(0,dtype=torch.int64);v=torch.empty((D,0),dtype=torch.float32)
    if initial_snapshot is not None:c,v=(x.clone()for x in initial_snapshot)
    root=t_sha(base);require(full_digest(base,c,v)==ledger.initial_sha,'exact initial compact native W digest')
    snapshots=[];rows=0;hash_s=score_s=update_s=0.;peak=len(c);steps=[]
    for i,l in enumerate(ledger.lessons):
      for r in l.rows:
        f=validate_record(r);t=time.perf_counter();s=private_scores(f,base,c,v);score_s+=time.perf_counter()-t
        require(t_sha(s)==r.pre,'actual pre-score exact sparse replay')
        t=time.perf_counter();norm=float(f.double().norm());h,_=waterfill(s,r.target,norm,r.budget);h*=r.dose;h*=r.alpha;ids=torch.where(h!=0)[0].contiguous()
        old=fetch(base,c,v,ids)
        new=(old.double()+f.double()[:,None]/norm*h[ids][None,:]).to(torch.float32)if len(ids)and not r.rejected else old
        require(int((new!=old).any(0).sum())==r.changed,'actual changed columns count')
        if len(ids):
          c1,v1=merge(c,v,ids,new.contiguous());keep=(v1.view(torch.int32)!=initial_columns(base,c1).view(torch.int32)).any(0);c=c1[keep].contiguous();v=v1[:,keep].contiguous()
          require(len(c)<=cap,'bounded actual compact changed columns')
        peak=max(peak,len(c));update_s+=time.perf_counter()-t
        t=time.perf_counter();post=private_scores(f,base,c,v);score_s+=time.perf_counter()-t
        require(t_sha(post)==r.post,'actual post-score exact sparse replay');rows+=1
      next_phase=ledger.lessons[i+1].phase if i+1<len(ledger.lessons)else None
      if l.W_sha or next_phase!=l.phase:
        t=time.perf_counter();s=full_digest(base,c,v);hash_s+=time.perf_counter()-t
        if l.W_sha:require(s==l.W_sha,'actual private lesson full W streaming digest')
        if next_phase!=l.phase:
          require(s==(ledger.A_sha,ledger.B1_sha,ledger.B3_sha)[l.phase],'actual phase full W streaming digest')
          snapshots.append((c.clone(),v.clone()));steps.append(dict(phase=l.phase,sha=s,columns=len(c),bytes=len(c)*2072))
    require(t_sha(base)==root and len(snapshots)==3-start_phase,'original compact base unchanged')
    return snapshots,dict(scored=rows,lessons=len(ledger.lessons),peak_columns=peak,score_s=score_s,update_s=update_s,hash_s=hash_s,phases=steps,base_bytes=base.numel()*4,peak_slab_bytes=32*V*4,logical_all_phase_bytes=base.numel()*4+sum(len(c)*2072 for c,v in snapshots))
