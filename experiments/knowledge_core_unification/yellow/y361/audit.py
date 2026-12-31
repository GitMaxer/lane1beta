"""Independent native physical/source certificate and finite-step monotone replay."""
import argparse,json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from ..y286.bridge import qualified
from ..y276.bank import canonical
from ..y295.native import unpack,pack,QUERIES
from ..y313.audit import independent_address,mix
from ..y327.audit import independent_selected
from ..y250.readout import target,metrics
from .native import SEEDS,ARMS,OPS,TRAIN,HELD,LANES,lane,width
from ..y360.monotone import update

def evaluate(doc):
    c=doc['capture'];m=c['manifest'];seed=m['seed']
    assert seed in SEEDS and c['physical_ticks']==1040 and c['calibration_ticks']==16 and c['rollback_exact'] and c['no_native_training'] and m['protocol']=='Y361-v1' and m['only_theta']
    w=world(seed+20000,20);body=w.body;a=Memory.acquire(body,('sense',),width=256,seed=seed);b=Memory.acquire(body,('sense',),width=512,seed=seed)
    assert a.generation==m['memory256'] and b.generation==m['memory512']
    names=np.random.default_rng(seed+734).permutation(tuple(sorted(w.states,key=lambda v:int(v.split('-')[-1])))).tolist();anchors=names[:4];subjects=names[4:];groups=dict(old=subjects[:8],new=subjects[8:])
    assert anchors==m['anchors'] and subjects==m['subjects'] and groups==m['groups'];truth=m['truth'];labels={}
    for s in names:
        key=(*HOME,'sense','agent',s,'patient');p,pins=qualified(a,key);assert (p,pins)==qualified(b,key)
        assert tuple(truth[s]['key'])==key and truth[s]['proof']==p and canonical(pins)==canonical(truth[s]['pins'])
        labels[s]=target(factual(body,_probe(key)).paired);np.testing.assert_array_equal(labels[s],truth[s]['target']);np.testing.assert_array_equal(independent_address(key,None),truth[s]['address'])
    obs={};ticks=checks=writes=coords=0
    def validate(r,s,t,arm,chosen,clock,cal=False):
        nonlocal ticks,checks
        assert r['source']==s and r['address_source']==chosen and r['cue']==t.format(s)
        assert canonical(r['pins'])==canonical(truth[s]['pins']) and canonical(r['address_pins'])==canonical(truth[chosen]['pins'])
        if not cal:assert r['proof']==truth[s]['proof']
        cue=unpack(r['cue_input']).astype(float);x=unpack(r['input']).astype(float);expected=mix(cue,independent_address(truth[s]['key'],None))
        np.testing.assert_allclose(x,expected.astype('<f4').astype(float),atol=2e-6,rtol=0.);checks+=64
        k=(s,t);v=(r['ids'],r['cue_input']['sha256'],r['input']['sha256'])
        if k in obs:assert obs[k]==v
        else:obs[k]=v
        salt=(TRAIN+HELD).index(t) if arm=='sham' else None
        drive=None if cal or arm=='off' else [independent_selected(truth[chosen]['key'],i,salt) for i in range(2)]
        assert r['drive']==drive
        first=None;features=dict.fromkeys(LANES);frames=r['rows'];assert len(frames)==(4 if cal else 8)
        for i,z in enumerate(frames):
            assert z['tick']==clock+1+i
            raw=unpack(z['raw']);aff=unpack(z['afferent']);q=unpack(z['sources'])
            assert raw.shape==aff.shape==q.shape==(128,) and np.all((q>=-2)&(q<=1))
            assert np.count_nonzero(q>=0)==z['current_events'] and np.array_equal(q==-1,raw==0)
            for v1 in z['lanes'].values():assert unpack(v1).shape==(2,128) and np.isfinite(unpack(v1)).all()
            if z['current_events'] and first is None:
                first=i
                basal=unpack(z['lanes']['basal']).astype(float);spikes=unpack(z['lanes']['spikes']).astype(float)
                for l,f in (('mesh',raw),('afferent',aff),('basal',basal-basal.mean(axis=1,keepdims=True)),('basalraw',basal),('spikes',spikes-spikes.mean(axis=1,keepdims=True))):
                    g=f.astype(float).reshape(-1);n=np.linalg.norm(g);features[l]=g/n if n>1e-12 else None
        assert first==r['first'];ticks+=len(frames)
        return features
    gaps=[[],[]];basals=[[],[]]
    assert len(m['cal'])==4
    for s,r in zip(anchors,m['cal'],strict=True):
        validate(r,s,QUERIES[0],'off',s,m['clock'][1],True);assert r['first'] is not None
        z=r['rows'][r['first']];v=unpack(z['lanes']['voltage']);th=unpack(z['lanes']['threshold']);refr=unpack(z['lanes']['refractory'])
        for cid in z['active']:
            gaps[cid].extend((v[cid]-th[cid])[refr[cid]<=0].astype(float).tolist());basals[cid].extend(unpack(z['lanes']['basal'])[cid][refr[cid]<=0].astype(float).tolist())
    assert m['eligible_counts']==list(map(len,gaps))
    def q90(x):
        a=sorted(x);i=.9*(len(a)-1);j=int(i);return a[j]+(a[min(j+1,len(a)-1)]-a[j])*(i-j)
    shifts=np.clip([q90(g) for g in gaps],0.,8.).astype('<f4');np.testing.assert_array_equal(shifts,m['shifts'])
    amplitudes=np.minimum(1.,.1*np.array([np.median(x) for x in basals])).astype('<f4');np.testing.assert_array_equal(amplitudes,m['amplitudes']);assert np.all(amplitudes>0)
    def summarise(rows):
        if not rows:return dict(count=0,mse=None)
        a,b=zip(*rows);return dict(count=len(rows),**metrics(np.asarray(a),np.asarray(b)))
    def direct(M,x,y,history):
        if history:
            _,ss,vh=np.linalg.svd(np.asarray(history),full_matrices=False);q=vh[ss>1e-10].T.copy()
        else:q=np.empty((256,0))
        u=x-q@(q.T@x);n=float(np.linalg.norm(u));e=y-x@M
        if n<=1e-8:return M.copy()
        return M+np.outer(u/n,e)*min(2,1/n)
    ac=c['arms']['address'];W=np.zeros((256,32));N=W.copy();history=[];targets=[];clock=m['clock'][1]
    stats=dict(repaired=0,fallback=0,old_improved=0,new_gain=0.,old_increase=0.,dose_increase=0.,source_updates=0,reference_total_frobenius=0.,candidate_total_frobenius=0.);scores={};missing=0
    def read_rows(rows,swapped=False):
        nonlocal missing
        vals={k:{g:[] for g in groups} for k in ('reference','candidate')};lex={k:[] for k in vals}
        expected=[(s,t,subjects[(i+1)%len(subjects)] if swapped else s) for i,s in enumerate(subjects) for t in HELD]
        assert len(rows)==len(expected)
        for r,(s,t,chosen) in zip(rows,expected,strict=True):
            f=validate(r,s,t,'address',chosen,clock);u=f['basal'];assert not r['writes']
            if u is None:missing+=1;continue
            g='old' if chosen in groups['old'] else 'new'
            for k,op,wire in (('reference',W,'basal_all2'),('candidate',N,'basal_monotone')):
                p=u@op;np.testing.assert_allclose(p,r['predictions'][wire],atol=1e-12,rtol=0.)
                vals[k][g].append((labels[chosen],p));lex[k].append((labels[s],p))
        return {k:{**{g:summarise(v) for g,v in vv.items()},'all':summarise(vv['old']+vv['new']),'lexical':summarise(lex[k])} for k,vv in vals.items()}
    for part in ('old','new'):
        ph=ac['phases'][part];expected=[(s,t) for s in groups[part] for t in TRAIN];assert len(ph['training'])==len(expected)
        for r,(s,t) in zip(ph['training'],expected,strict=True):
            f=validate(r,s,t,'address',s,clock);clock+=8;u=f['basal']
            if u is None:missing+=1;continue
            y=labels[s];oldW=W;W=direct(W,u,y,history);prev=N;base=direct(prev,u,y,history);N,v=update(prev,u,y,history,targets);stats['reference_total_frobenius']+=float(np.linalg.norm(W-oldW));stats['candidate_total_frobenius']+=float(np.linalg.norm(N-prev))
            rw=r['writes']['basal_all2'];rn=r['writes']['basal_monotone'];assert rw['teacher']==rn['teacher']==s
            assert rw['after_sha256']==pack(W,'<f8')['sha256'] and rn['after_sha256']==pack(N,'<f8')['sha256'];coords+=W.size+N.size;writes+=2
            # Recompute actual finite constraint directly, independent of recorded stats.
            if history:
                X=np.asarray(history);Y=np.asarray(targets)
                before=abs(Y-X@prev);after=abs(Y-X@N);oldinc=float(np.max(after-before));assert oldinc<=1e-10
                stats['old_increase']=max(stats['old_increase'],oldinc)
            dose=float(np.max(np.linalg.norm(N-prev,axis=0)-np.linalg.norm(base-prev,axis=0)));assert dose<=1e-10
            assert float(np.max(abs(y-u@N)-abs(y-u@base)))<=1e-10;stats['dose_increase']=max(stats['dose_increase'],dose)
            for k in ('repaired','fallback','old_improved','new_gain'):assert abs(v[k]-rn[k])<=1e-10;stats[k]+=v[k]
            history.append(u);targets.append(y);stats['source_updates']+=1
        np.testing.assert_array_equal(W,unpack(ph['operators']['basal_all2']));np.testing.assert_array_equal(N,unpack(ph['operators']['basal_monotone']))
        scores[part]=read_rows(ph['read'])
    swap=read_rows(ac['swap'],True);assert ticks==1040
    r=scores['new']['reference'];n=scores['new']['candidate']
    gates=dict(physical=missing==0 and all(v['count']==16 for v in (r['old'],r['new'],n['old'],n['new'])) and swap['candidate']['all']['count']==32,
        old_error=stats['old_increase']<=1e-10,dose=stats['dose_increase']<=1e-10,held_old=n['old']['mse']<=r['old']['mse']+1e-12,
        held_new=n['new']['mse']<.95*r['new']['mse'],presence=all(n[g]['mask_balanced_accuracy']>=r[g]['mask_balanced_accuracy'] for g in groups),
        swap=swap['candidate']['all']['mse']<=swap['reference']['all']['mse']+1e-12)
    return dict(seed=seed,physical_ticks=ticks,input_coordinates=checks,actual_operator_updates=writes,exact_operator_coordinates=coords,physical_missing=missing,stats=stats,scores=scores,swap=swap,gates=gates,qualified=all(gates.values()))
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[evaluate(json.loads(f.read_text())) for f in a.paths];print([(v['seed'],v['gates'],v['stats'],[(k,v['scores']['new'][k]['old']['mse'],v['scores']['new'][k]['new']['mse']) for k in ('reference','candidate')]) for v in res]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
