"""Independent arithmetic, exact physical pin and counterfactual lifecycle replay."""
import argparse,json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from ..y276.bank import canonical,digest
from ..y286.bridge import qualified
from ..y295.native import unpack,pack
from ..y313.audit import independent_address,mix
from ..y250.readout import target
from ..y329.native import TRAIN,HELD
from .native import SEEDS

def step(M,x,y,rows):
    if rows:
        _,s,Vh=np.linalg.svd(np.stack(rows),full_matrices=False)
        Q=Vh[s>1e-10].T.copy()
    else:Q=np.empty((256,0))
    u=x-Q@(Q.T@x);n=float(np.linalg.norm(u));e=y-x@M
    if n<=1e-8:return M.copy()
    return M+np.outer(u/n,e)*min(2,1/n)

def check(doc):
    seed=doc['seed'];assert seed in SEEDS and doc['physical_ticks']==96 and doc['owner_after']==doc['control_after'] and doc['rollback_exact']
    w=world(seed+20000,4);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);large=Memory.acquire(w.body,('sense',),width=512,seed=seed)
    assert m.generation==doc['memory'];names=sorted(w.states);labels={};keys={}
    for s in names:
        k=(*HOME,'sense','agent',s,'patient');keys[s]=k;p,pins=qualified(m,k);v=doc['truth'][s]
        assert (p,pins)==qualified(large,k) and tuple(v['key'])==k and v['proof']==p and canonical(pins)==canonical(v['pins'])
        y=target(factual(w.body,_probe(k)).paired);np.testing.assert_array_equal(y,v['target']);labels[s]=y
    seq=[(s,t.format(s),True) for s in names for t in TRAIN]+[(s,HELD[0].format(s),False) for s in names]
    M=np.zeros((256,32));xs=[];admitted=[];reads=[];firsts={s:0 for s in names}
    for i,((s,t,acquire),r,c) in enumerate(zip(seq,doc['records'],doc['control'],strict=True)):
        assert r['source']==c['source']==s and r['text']==c['text']==t and r['acquire']==acquire and tuple(r['key'])==keys[s]
        p,q=qualified(m,keys[s]);assert r['proof']==p and canonical(r['pins'])==canonical(q)
        x=unpack(r['input']).astype(float);cue=unpack(r['cue_input']).astype(float)
        np.testing.assert_allclose(x,mix(cue,independent_address(keys[s],None)),atol=2e-6,rtol=0.)
        assert all(r[k]==c[k] for k in ('ids','cue_input','input'))
        first=None;feature=None
        assert len(r['rows'])==len(c['rows'])==4
        for j,(f,g) in enumerate(zip(r['rows'],c['rows'],strict=True)):
            assert f['tick']==doc['start']+i*4+j+1 and {k:v for k,v in f.items() if k!='basal'}==g
            raw=unpack(f['raw']);src=unpack(f['sources'])
            assert raw.shape==src.shape==(1,128) and np.array_equal(src==-1,raw==0) and np.isin(src,(-2,-1,0,1)).all()
            assert set(map(int,f['basal']))==set(f['active'])
            z=np.zeros((2,128))
            for k,v in f['basal'].items():
                a=unpack(v);assert a.shape==(1,128) and np.isfinite(a).all() and (a>=0).all();z[int(k)]=a
            assert set(map(int,np.unique(src[src>=0])))<=set(f['active'])
            z-=z.mean(axis=1,keepdims=True);y=z.ravel();n=float(np.linalg.norm(y))
            if first is None and np.any(src>=0) and n>1e-12:first=j;feature=y/n
        assert first==r['first']
        if first is None:
            assert r['physical'] is None and r['feature'] is None
            continue
        physical=digest(canonical([doc['native_owner'],r['epoch'],keys[s],p,q,r['ids'],r['input'],r['rows'][first]]))
        assert physical==r['physical'];np.testing.assert_array_equal(feature,unpack(r['feature']))
        if acquire:
            M=step(M,feature,labels[s],xs);xs.append(feature);admitted.append((s,feature));firsts[s]+=1
        else:
            pred=feature@M;np.testing.assert_array_equal(pred,r['prediction']);reads.append(float(np.mean((pred-labels[s])**2)))
    np.testing.assert_array_equal(M,unpack(doc['M']))
    retained=np.zeros_like(M);xs=[]
    for s,v in admitted:
        if s==doc['revoked']:continue
        retained=step(retained,v,labels[s],xs);xs.append(v)
    np.testing.assert_array_equal(retained,unpack(doc['retained_M']))
    assert doc['removed']['revoked_events']==firsts[doc['revoked']] and len(admitted)==doc['admissions']
    assert len(doc['refusals'])==7
    return dict(seed=seed,physical_ticks=96,admitted=len(admitted),admitted_by_source=firsts,read_count=len(reads),held_mse=float(np.mean(reads)) if reads else None,exact_coordinates=2*M.size,refusals=doc['refusals'],qualified=all(firsts.values()) and len(reads)==4)

def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    z=[check(json.loads(x.read_text())) for x in a.paths];print(z);a.out.write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
