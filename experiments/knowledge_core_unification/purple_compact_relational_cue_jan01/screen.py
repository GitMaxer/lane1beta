"""Conservative cue-score bounds directly in distributed Walsh signal.

No exact decode, source content or fit labels in the bound. Geometry-only
correlation and simplex feasibility constrain every candidate's field. This
is a diagnostic/pruning certificate, not a proposal or factual read.
"""
from collections import defaultdict
import numpy as np
from ..hkb.contract import require
from ..hkb.compact_hybrid import _unpack,_scale
from ..hkb.superposition import TOL
from ..purple_compact_walsh_jan01.walsh import Layout,PairCache,exact_gram
from ..purple_compact_sole_jan01.carrier import page_valid
from ..purple_hkb_delta_issuance_jan01.directory import records,descriptor
from .metric import PARAMS,huber

PAD=1e-5 # 512*1e-8 + conservative floating error and source parity
def signal_bounds(page,pairs):
    layout=Layout.from_page(page,False);n,k=layout.n,layout.k
    anchor=(6*n+7)//8 if layout.geo=='hybrid'else 0
    signal=_unpack(page.payload[anchor:],layout.rows,page.mode,_scale(layout.width,n,layout.geo))
    require(signal is not None and np.isfinite(signal).all(),'malformed compact signal')
    g=exact_gram(layout,pairs).astype(float)/layout.rows
    z=layout.adjoint(signal);blocks=g.reshape(n*k,n,k)
    lo=blocks[:,:,:3].min(axis=2);hi=blocks[:,:,:3].max(axis=2)
    if k==4:
        lo+=np.minimum(blocks[:,:,3],0.);hi+=np.maximum(blocks[:,:,3],0.)
    low=np.empty(n*k);high=np.empty(n*k)
    for j in range(n*k):
        r,i=divmod(j,k);other_low=lo[j].sum()-lo[j,r];other_high=hi[j].sum()-hi[j,r]
        if i<3:
            if k==4:other_low+=min(0.,blocks[j,r,3]);other_high+=max(0.,blocks[j,r,3])
            same=np.delete(blocks[j,r,:3],i);mn=float(same.min());mx=float(same.max())
            low[j]=(z[j]-PAD-other_high-mx)/(1-mx)if mx<1-1e-12 else 0
            high[j]=(z[j]+PAD-other_low-mn)/(1-mn)if mn<1-1e-12 else 1
        else:
            other_low+=blocks[j,r,:3].min();other_high+=blocks[j,r,:3].max()
            low[j]=z[j]-PAD-other_high;high[j]=z[j]+PAD-other_low
    low=low.reshape(n,k).clip(0,1);high=high.reshape(n,k).clip(0,1)
    require(np.all(low<=high+PAD),'empty bound')
    if anchor:
        bits=np.unpackbits(np.frombuffer(page.payload[:anchor],np.uint8),bitorder='little')
        require(not bits[6*n:].any(),'bad anchors')
        levels=bits[:6*n].reshape(-1,6)@np.array([1,2,4,8,16,32],dtype=np.uint8)
        low=np.column_stack((levels/63.,low));high=np.column_stack((levels/63.,high))
    else:low=low[:,(3,0,1,2)];high=high[:,(3,0,1,2)]
    out={};pos=0
    for s in page.slots:
        l=len(s.indices());out[s.key]={i:(a,b)for i,a,b in zip(s.indices(),low[pos:pos+l],high[pos:pos+l],strict=True)};pos+=l
    return out

def lower_scores(cue,bounds):
    q=np.array([(l/63.,*p)for i,l,p in cue.rows if i in bounds])
    b=[bounds[i]for i,_,_ in cue.rows if i in bounds];n=len(b)
    if n<PARAMS['min_overlap']or n/len(cue.rows)<PARAMS['min_coverage']:return None
    low=q-np.array([hi for _,hi in b]);high=q-np.array([lo for lo,_ in b])
    gap=np.maximum(0,np.maximum(low,-high))
    pen=1-n/len(cue.rows);weights=np.array((.5,.25,.25,.25))
    raw=float(np.mean(np.sum(huber(gap)*weights,axis=1))+pen)
    nearest=float(np.mean(np.sum(gap**2*weights,axis=1))+pen)
    # Convexity: h(a)+h(b)>=2*h((a-b)/2). Pair intervals yield
    # a certified lower bound on the median-centered loss for any shift.
    i,j=np.triu_indices(n,1);pairgap=np.maximum(0,np.maximum(low[i]-high[j],low[j]-high[i]))/2
    rel=float(np.mean(np.sum(huber(pairgap)*weights,axis=1))+pen)
    return dict(nearest=max(0.,nearest-PAD),huber=max(0.,raw-PAD),relative=max(0.,rel-PAD),scalar=max(0.,float(np.mean(gap[:,0]))+pen-PAD),blend=max(0.,PARAMS['weight']*raw+(1-PARAMS['weight'])*rel-PAD))

class Screen:
    """Generation-pinned diagnostic with bounded geometry-only PairCache."""
    def __init__(self,issue,budget=256<<10):
        self.issue=issue;self.pairs=PairCache(budget)
    def batch(self,cues):
        x=self.issue;require(x.current() and 1<=len(cues)<=8,'stale or invalid screen')
        inv=records(x.root);groups=defaultdict(set);rows=[{}for _ in cues]
        for j,q in enumerate(cues):
            for k,(mask,_)in inv.items():
                overlap=(int(mask,16)&q.field.mask).bit_count()
                if k[0]==q.scope and k[1]in q.contexts and k[2:5]==(q.time,q.predicate,q.role)and k[6]==q.to and overlap>=PARAMS['min_overlap'] and overlap/len(q.field.rows)>=PARAMS['min_coverage']:groups[x.memory._index[k]].add(j)
        for pid,js in groups.items():
            p=x.pages[pid];require(page_valid(p,x.memory.owner,x.memory.policy)and all(inv.get(s.key)==descriptor(s)for s in p.slots),'unqualified screen page')
            bounds=signal_bounds(p,self.pairs)
            for j in js:
                q=cues[j]
                for s in p.slots:
                    k=s.key
                    if k[0]!=q.scope or k[1]not in q.contexts or k[2:5]!=(q.time,q.predicate,q.role)or k[6]!=q.to:continue
                    score=lower_scores(q.field,bounds[k])
                    if score is not None:rows[j][k]=score
        require(x.current(),'stale screen')
        return tuple(rows)
