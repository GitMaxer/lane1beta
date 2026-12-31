"""Independent native witness, source proof, finite M update and revision audit."""
import argparse,json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,report
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from ..y286.bridge import qualified
from ..y276.bank import canonical,digest
from ..y295.native import unpack,pack
from ..y313.audit import independent_address,mix
from ..y329.native import TRAIN,HELD
from ..y250.readout import metrics,target
from ..y332.geometry import old_span
from ..y334.secant import step
from ..y360.monotone import update
from .native import SEEDS

def check(doc):
    seed=doc['seed'];assert seed in SEEDS and doc['physical_ticks']==324 and doc['rollback_exact']
    a,b=doc['arms']['reference'],doc['arms']['candidate'];assert a['owner_after']==b['owner_after']
    w=world(seed+20000,8);mem=Memory.acquire(w.body,('sense',),width=256,seed=seed);large=Memory.acquire(w.body,('sense',),width=512,seed=seed)
    names=sorted(w.states);groups=dict(old=names[:4],new=names[4:]);assert groups==doc['groups']
    keys={s:(*HOME,'sense','agent',s,'patient') for s in names};labels={}
    for s,k in keys.items():
        p,q=qualified(mem,k);v=doc['truth'][s];assert (p,q)==qualified(large,k) and tuple(v['key'])==k and v['proof']==p and canonical(q)==canonical(v['pins'])
        labels[s]=target(factual(w.body,_probe(k)).paired);np.testing.assert_array_equal(labels[s],v['target'])
    obs={};ticks=0;coords=0;missing=0
    def validate(r,s,t,clock,acquire,mem):
        nonlocal ticks,missing
        k=keys[s];p,q=qualified(mem,k)
        assert r['source']==s and r['text']==t and r['acquire']==acquire and tuple(r['key'])==k and r['proof']==p and canonical(r['pins'])==canonical(q)
        x=unpack(r['input']).astype(float);cue=unpack(r['cue_input']).astype(float)
        np.testing.assert_allclose(x,mix(cue,independent_address(k,None)),atol=2e-6,rtol=0.)
        obskey=(s,t);v=(r['ids'],r['cue_input']['sha256'],r['input']['sha256'])
        if obskey in obs:assert obs[obskey]==v
        else:obs[obskey]=v
        first=None;feature=None;assert len(r['rows'])==4
        for j,f in enumerate(r['rows']):
            assert f['tick']==clock+j+1
            raw=unpack(f['raw']);src=unpack(f['sources'])
            assert raw.shape==src.shape==(1,128) and np.array_equal(src==-1,raw==0) and np.isin(src,(-2,-1,0,1)).all()
            assert set(map(int,f['basal']))==set(f['active'])
            z=np.zeros((2,128))
            for k0,v0 in f['basal'].items():
                a0=unpack(v0);assert a0.shape==(1,128) and np.isfinite(a0).all() and (a0>=0).all();z[int(k0)]=a0
            assert set(map(int,np.unique(src[src>=0])))<=set(f['active'])
            z-=z.mean(axis=1,keepdims=True);y=z.ravel();n=float(np.linalg.norm(y))
            if first is None and np.any(src>=0) and n>1e-12:first=j;feature=y/n
        assert first==r['first'];ticks+=4
        if first is None:
            missing+=1;assert r['physical'] is None and r['feature'] is None;return None
        physical=digest(canonical([doc['native_owner'],r['epoch'],k,p,q,r['ids'],r['input'],r['rows'][first]]))
        assert physical==r['physical'];np.testing.assert_array_equal(feature,unpack(r['feature']));return feature
    def direct(M,x,y,xs):
        return step(M,x,y,old_span(xs,256),2)[0]
    def summarise(rows):
        if not rows:return dict(count=0,mse=None)
        aa,bb=zip(*rows);return dict(count=len(rows),**metrics(np.stack(aa),np.stack(bb)))
    scores={};stats=dict(repaired=0,old_improved=0,old_increase=0.,dose_increase=0.,reference_total_frobenius=0.,candidate_total_frobenius=0.)
    for arm,ac in doc['arms'].items():
        clock=doc['start'];M=np.zeros((256,32));xs=[];ys=[];ss=[];scores[arm]={}
        for part in ('old','new'):
            ph=ac['phases'][part];expected=[(s,t.format(s)) for s in groups[part] for t in TRAIN]
            assert len(ph['training'])==len(expected)
            for r,(s,t) in zip(ph['training'],expected,strict=True):
                x=validate(r,s,t,clock,True,mem);clock+=4
                if x is None:continue
                y=labels[s];prev=M;ref=direct(M,x,y,xs)
                if arm=='candidate':
                    M,v=update(M,x,y,xs,ys)
                    if xs:
                        X=np.asarray(xs);Y=np.asarray(ys);oldinc=float(np.max(abs(Y-X@M)-abs(Y-X@prev)));assert oldinc<=1e-10
                        stats['old_increase']=max(stats['old_increase'],oldinc)
                    dose=float(np.max(np.linalg.norm(M-prev,axis=0)-np.linalg.norm(ref-prev,axis=0)));assert dose<=1e-10
                    assert float(np.max(abs(y-x@M)-abs(y-x@ref)))<=1e-10
                    stats['dose_increase']=max(stats['dose_increase'],dose);stats['repaired']+=v['repaired'];stats['old_improved']+=v['old_improved']
                else:M=ref
                stats[arm+'_total_frobenius']+=float(np.linalg.norm(M-prev))
                assert r['operator']==pack(M,'<f8')['sha256'];coords+=M.size;xs.append(x);ys.append(y);ss.append(s)
            np.testing.assert_array_equal(M,unpack(ph['M']))
            rows={g:[] for g in groups};expected=[(s,t.format(s)) for s in (groups['old'] if part=='old' else names) for t in HELD]
            assert len(ph['read'])==len(expected)
            for r,(s,t) in zip(ph['read'],expected,strict=True):
                x=validate(r,s,t,clock,False,mem);clock+=4
                if x is not None:
                    pred=x@M;np.testing.assert_array_equal(pred,r['prediction']);rows['old' if s in groups['old'] else 'new'].append((labels[s],pred))
            scores[arm][part]={k:summarise(v) for k,v in rows.items()}
        assert clock==doc['start']+160
        if arm=='candidate':events=list(zip(ss,xs,ys,strict=True))
    for part in ('old','new'):
        for section in ('training','read'):
            for r,z in zip(a['phases'][part][section],b['phases'][part][section],strict=True):
                assert all(r[k]==z[k] for k in ('source','text','ids','cue_input','input','rows','first','feature'))
    rev=doc['revision'];s=rev['source'];assert s==groups['new'][-1] and rev['delta']['revoked_events']==sum(s0==s for s0,_,_ in events) and len(rev['refusals'])==3
    w.body.write(report('obs-'+s,'red',s,w.states[s],revision=1),expected_prior=0);mem=mem.refresh()
    R=np.zeros((256,32));xs=[];ys=[]
    for s0,x,y in events:
        if s0==s:continue
        R,_=update(R,x,y,xs,ys);xs.append(x);ys.append(y)
    np.testing.assert_array_equal(R,unpack(rev['retained']));coords+=R.size
    rr=rev['reacquire'];x=validate(rr,s,TRAIN[0].format(s),doc['start']+160,True,mem)
    if x is not None:
        y=target(factual(w.body,_probe(keys[s])).paired);R,_=update(R,x,y,xs,ys)
    np.testing.assert_array_equal(R,unpack(rev['M']));coords+=R.size
    assert ticks==324
    old=scores['reference']['new'];new=scores['candidate']['new']
    gates=dict(physical=missing==0 and all(v['count']==8 for v in (old['old'],old['new'],new['old'],new['new'])),old_error=stats['old_increase']<=1e-10,dose=stats['dose_increase']<=1e-10,
        held_old=new['old']['mse']<=old['old']['mse']+1e-12,held_new=new['new']['mse']<.95*old['new']['mse'],
        presence=all(new[g]['mask_balanced_accuracy']>=old[g]['mask_balanced_accuracy'] for g in groups),revision=x is not None and rev['delta']['revoked_events']==2)
    return dict(seed=seed,physical_ticks=ticks,exact_coordinates=coords,physical_missing=missing,stats=stats,scores=scores,gates=gates,qualified=all(gates.values()),revision_refusals=rev['refusals'])
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[check(json.loads(f.read_text())) for f in a.paths];print([(v['seed'],v['gates'],v['stats'],v['scores']['candidate']['new']) for v in res]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
