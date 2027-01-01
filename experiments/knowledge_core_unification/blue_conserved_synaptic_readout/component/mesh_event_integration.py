"""Read-only, same-width event-aware temporal MESH integration.
Actual archived MESH activity and native final_source tags are observed; no
HKB role inference, new physical events, network updates or decoder execution.
"""
from pathlib import Path
import argparse,base64,hashlib,lzma,json,time
import numpy as np
MODES=('final','mean','ema','moment','direct','zonal','zonal_sham','path')

def decode(blob):
    p=base64.b64decode(blob['b64'],validate=True);shape=tuple(blob['shape']);dtype={'torch.float32':'<f4','torch.int64':'<i8'}[blob['dtype']]
    if len(p)!=blob['bytes'] or hashlib.sha256(repr((blob['dtype'],shape)).encode()+p).hexdigest()!=blob['sha']:raise ValueError('bad native receipt')
    return np.frombuffer(p,dtype=dtype).reshape(shape)

class MeshTape:
    def __init__(self,width,zones,steps,seed=17207):
        if type(width)!=int or width<1 or type(zones)!=int or zones<1 or type(steps)!=int or not 1<=steps<=64:raise ValueError('extent')
        self.width=width;self.zones=zones;self.steps=steps;self.count=0;self.first_tick=None
        # All mechanisms output exactly the same population width; separate
        # bookkeeping of current direct events and recurrence, not a decoder.
        self.total=np.zeros(width);self.ema=np.zeros(width);self.moment=np.zeros(width);self.direct=np.zeros(width);self.zonal=np.zeros(width);self.sham=np.zeros(width);self.path=np.zeros(width);self.last=np.zeros(width);self.prev=np.zeros(width);self.count_direct=np.zeros(width);self.count_recur=np.zeros(width)
        g=np.random.default_rng(seed);self.signs=g.choice([-1.,1.],size=(zones,width));self.perm=g.permutation(width)
    def add(self,tick,activity,tags):
        if type(tick)!=int or self.count>=self.steps or (self.first_tick is not None and tick!=self.first_tick+self.count):raise ValueError('clock')
        x=np.asarray(activity);q=np.asarray(tags)
        if x.shape!=(self.width,) or q.shape!=x.shape or x.dtype.kind!='f' or q.dtype.kind not in 'iu' or not np.isfinite(x).all() or (x<0).any() or (x>2).any() or (q<-2).any() or (q>=self.zones).any():raise ValueError('native source/shape')
        if np.any((x>0)&(q==-1)) or np.any((x==0)&(q!=-1)):raise ValueError('activity/tag inconsistency')
        if self.first_tick is None:self.first_tick=tick
        x=x.astype(np.float64);t=self.count;w=(2*t-(self.steps-1))/max(self.steps-1,1);pos=q>=0;direct=x*pos;recur=q==-2
        # source tag -2 is actual recurrent winner, not a new HKB delivery.
        z=np.where(pos,self.signs[q.clip(0),np.arange(self.width)],0.);sh=np.where(pos,self.signs[q.clip(0),self.perm],0.)
        self.total+=x;self.ema=.65*self.ema+x;self.moment+=w*x;self.direct+=w*direct
        self.zonal+=w*direct*z;self.sham+=w*direct*sh;self.path+=w*(x-self.prev);self.last=x;self.prev=x;self.count_direct+=pos;self.count_recur+=recur;self.count+=1
    def finish(self):
        if self.count!=self.steps:raise ValueError('not completed')
        scale=max(self.steps,1);mean=self.total/scale;ema=self.ema*(1-.65)/(1-.65**scale)
        # Diagnostic equal-width mixed moments. No change to native SLL.
        return {'final':self.last.copy(),'mean':mean,'ema':ema,'moment':mean+self.moment/scale,'direct':mean+self.direct/scale,'zonal':mean+self.zonal/scale,'zonal_sham':mean+self.sham/scale,'path':mean+self.path/scale}

def encode(x,q,seed=17207):
    m=MeshTape(x.shape[1],2,len(x),seed)
    for i,(v,t) in enumerate(zip(x,q,strict=True)):m.add(i,v,t)
    return m.finish(),(int(m.count_direct.sum()),int(m.count_recur.sum()))

def tape(capture):
    c=capture['final'];f=c['frames'];assert len(f)==8
    if [v['tick'] for v in f]!=list(range(c['start']+1,c['start']+9)):raise ValueError('native clock drift')
    x=np.stack([decode(r['mesh']).reshape(-1) for r in f]);q=np.stack([decode(r['final_source']).reshape(-1) for r in f]);sp=np.stack([decode(r['spikes']) for r in f]);return x,q,sp

def compare(a,b):
    d=abs(a-b);return dict(exact=bool(np.array_equal(a,b)),l2=float(np.linalg.norm(d)),max_abs=float(d.max(initial=0)),material=bool(d.max(initial=0)>1e-6))

def run(folder):
    out=[]
    for path in sorted(folder.glob('*_raw.json.xz')):
        seed=int(path.name.split('_')[0]);raw=json.loads(lzma.decompress(path.read_bytes()))
        for c in raw:
            arms=c['arms'];names=('balanced_relative','balanced_permuted') if 'balanced_relative' in arms else ('unread_first','repeat_prefix') if 'unread_first' in arms else ('relative','permuted_amplitude');pairs=[('observe','reverse_order'),names]
            for k,l in pairs:
                x,q,s=tape(arms[k]['captures'][0]);y,r,z=tape(arms[l]['captures'][0]);A,ca=encode(x,q);B,cb=encode(y,r)
                # Explicit contrived order controls on actual frames; no
                # claim to have rerun physical MESH with reversed dynamics.
                ix=np.r_[np.arange(4),np.arange(7,3,-1)];R,_=encode(x[ix],q[ix]); interior=np.r_[np.arange(4),np.arange(6,3,-1),7];I,_=encode(x[interior],q[interior]);swap=np.where(q>=0,1-q,q);Z,_=encode(x,swap);
                out.append(dict(seed=seed,key=c['key'],arms=[k,l],width=x.shape[1],direct_recur_a=ca,direct_recur_b=cb,frame_activity=compare(x,y),frame_tags_different=int((q!=r).sum()),local_spike_different=int((s!=z).sum()),actual={m:compare(A[m],B[m]) for m in MODES},detached_reversal={m:compare(A[m],R[m]) for m in MODES},detached_interior_reversal={m:compare(A[m],I[m]) for m in MODES},detached_zone_swap={m:compare(A[m],Z[m]) for m in MODES}))
    return dict(scope='archived actual native MESH frames and final-source tags, diagnostic only; no new native or component ticks, no learned decoder',rows=out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(run(a.folder),indent=2,allow_nan=False))
