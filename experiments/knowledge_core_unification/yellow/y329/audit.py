"""Independent audit of equal-time additional old teacher-free physical protection geometry."""
import argparse,json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from ..y286.bridge import qualified
from ..y276.bank import canonical
from ..y295.native import unpack,pack
from ..y313.audit import independent_address,mix
from ..y250.readout import target,metrics
from .native import SEEDS,ARMS,TRAIN,HELD,ANCHORS

def evaluate(doc):
    c=doc['capture'];seed=c['seed'];assert seed in SEEDS and c['physical_ticks']==640 and not c['native_training'] and c['rollback_exact'] and c['withdrawal_denied']
    w=world(seed+20000,16);body=w.body;m=Memory.acquire(body,('sense',),width=256,seed=seed);large=Memory.acquire(body,('sense',),width=512,seed=seed)
    assert c['memory256_generation']==m.generation and c['memory512_generation']==large.generation
    names=np.random.default_rng(seed+734).permutation(tuple(sorted(w.states,key=lambda v:int(v.split('-')[-1])))).tolist();groups=dict(old=names[:8],new=names[8:]);assert groups==c['groups'];truth=c['truth'];labels={}
    for s in names:
        key=(*HOME,'sense','agent',s,'patient');p,pins=qualified(m,key);assert (p,pins)==qualified(large,key)
        assert tuple(truth[s]['key'])==key and truth[s]['proof']==p and canonical(pins)==canonical(truth[s]['pins'])
        labels[s]=target(factual(body,_probe(key)).paired);np.testing.assert_array_equal(labels[s],truth[s]['target'])
    observed_inputs={};d=len(labels[names[0]]);Ws={a:np.zeros((128,d),dtype='<f8') for a in ARMS};old={'afferent':[],'mesh':[],'augmented':[]};Q={};history=[];checks=0;ticks=0;miss=0;writes=0;phase_score={};maxold=0.;bitwise=0;coords=0;late={'old':0,'new':0}
    def validate(r,s,template,training):
        nonlocal checks,ticks,miss
        assert r['source']==s and r['cue']==template.format(s) and canonical(r['pins'])==canonical(truth[s]['pins']) and r['proof']==truth[s]['proof']
        cue=unpack(r['cue_input']).astype(float);x=unpack(r['input']).astype(float);expected=mix(cue,independent_address(truth[s]['key'],None))
        np.testing.assert_allclose(x,expected.astype('<f4').astype(float),atol=2e-6,rtol=0.);checks+=64
        k=(s,template);v=(r['ids'],r['cue_input']['sha256'],r['input']['sha256'])
        if k in observed_inputs:assert observed_inputs[k]==v
        else:observed_inputs[k]=v
        first=None;features={};frames=r['rows'];assert len(frames)==(8 if training else 4)
        for i,z in enumerate(frames):
            assert z['tick']==frames[0]['tick']+i
            a=unpack(z['raw']);b=unpack(z['afferent']);q=unpack(z['source_map']);assert a.shape==b.shape==q.shape==(128,) and np.all((q>=-2)&(q<=1))
            assert np.count_nonzero(q>=0)==z['current_events'] and np.array_equal(q==-1,a==0)
            if z['current_events'] and first is None:
                first=i
                for l,f in (('afferent',b),('mesh',a)):
                    g=f.astype(float);n=np.linalg.norm(g);features[l]=g/n if n>1e-12 else None
        assert first==r['first'];ticks+=len(frames)
        if first is None:miss+=1;features=dict.fromkeys(('afferent','mesh'))
        else:miss+=int(any(x is None for x in features.values()))
        return features,frames[0]['tick']
    end=None
    for part in ('old','new'):
        ph=c['phases'][part];expected=[(s,t) for s in groups[part] for t in TRAIN];assert len(ph['training'])==len(expected)
        for r,(s,t) in zip(ph['training'],expected,strict=True):
            f,clock=validate(r,s,t,True)
            if end is not None:assert clock==end+1
            end=clock+7
            if r['first'] is None:assert not r['writes'];continue
            late[part]+=int(r['first']>=4)
            teacher=groups[part][(groups[part].index(s)+1)%len(groups[part])]
            for arm in ARMS:
                lane='mesh' if arm.startswith('mesh') else 'afferent';u=f[lane];v=r['writes'][arm];assigned=teacher if arm.endswith('shuffled') else s;assert v['teacher']==assigned
                prev=Ws[arm]
                if arm=='no_write' or u is None :
                    assert not v['applied'] and v['after_sha256']==pack(prev,'<f8')['sha256'];continue
                protect_lane='augmented' if arm=='afferent_augmented' else lane;q=Q.get(protect_lane) if part=='new' and (arm.endswith('protect') or arm=='afferent_augmented') else None
                direction=u if q is None else u-q@(q.T@u)
                n=float(np.linalg.norm(direction))
                if n<=1e-8:
                    assert not v['applied'] and v['after_sha256']==pack(prev,'<f8')['sha256'];continue
                delta=np.outer(direction/n,labels[assigned]-u@prev);updated=prev+delta
                assert v['applied'] and abs(v['delta_norm']-float(np.linalg.norm(delta)))<=1e-10
                if q is not None and q.size:
                    drift=float(np.max(abs(np.asarray(old[protect_lane])@delta)));maxold=max(maxold,drift);assert drift<=1e-9
                assert v['after_sha256']==pack(updated,'<f8')['sha256'];coords+=updated.size;bitwise+=updated.size;writes+=1;Ws[arm]=updated
            if part=='old':
                for lane,u in f.items():
                    if u is not None:old[lane].append(u)
                if f['afferent'] is not None:old['augmented'].append(f['afferent'])
            history.append((f['afferent'],labels[s]))
        if part=='old':
            expected_anchors=[(s,t) for s in groups['old'] for t in ANCHORS];assert len(ph['anchors'])==len(expected_anchors)
            for r,(s,t) in zip(ph['anchors'],expected_anchors,strict=True):
                f,clock=validate(r,s,t,True);assert clock==end+1;end=clock+7;assert not r['writes'] and not r['predictions']
                if f['afferent'] is not None:old['augmented'].append(f['afferent'])
            for lane,rs in old.items():
                if rs:
                    _,s0,vh=np.linalg.svd(np.asarray(rs),full_matrices=False);Q[lane]=vh[s0>1e-10].T.copy()
                else:Q[lane]=np.empty((128,0))
            assert c['protected_ranks']=={k:v.shape[1] for k,v in Q.items()}
        for arm in ARMS:np.testing.assert_array_equal(Ws[arm].view('<u8'),unpack(ph['operators'][arm]).view('<u8'))
        expected=[(s,t) for s in names for t in HELD];assert len(ph['read'])==len(expected)
        values={a:{k:[] for k in groups} for a in (*ARMS,'nearest')}
        for r,(s,t) in zip(ph['read'],expected,strict=True):
            f,clock=validate(r,s,t,False);assert clock==end+1
            group='old' if s in groups['old'] else 'new'
            for arm in ARMS:
                lane='mesh' if arm.startswith('mesh') else 'afferent';u=f[lane]
                observed=r['predictions'].get(arm)
                if u is None:assert observed is None;continue
                pred=u@Ws[arm];np.testing.assert_allclose(pred,observed,rtol=0.,atol=1e-10)
                values[arm][group].append((labels[s],pred))
            if f['afferent'] is not None:
                cand=[(float(f['afferent']@u),j) for j,(u,_) in enumerate(history) if u is not None]
                if cand:
                    ix=max(cand)[1];values['nearest'][group].append((labels[s],history[ix][1]))
        def summarise(rows):
            if not rows:return dict(count=0,mse=None)
            a,b=zip(*rows);return dict(count=len(rows),**metrics(np.asarray(a),np.asarray(b)))
        phase_score[part]={a:{k:summarise(v) for k,v in ar.items()} for a,ar in values.items()}
    assert ticks==640
    A=phase_score['old'];B=phase_score['new'];P=B['afferent_augmented'];L=B['afferent_local'];S=B['afferent_shuffled'];N=B['no_write']
    def good(k):
        x=P[k]['mse'];return x is not None and x<=.95*min(S[k]['mse'],N[k]['mse'])
    gates=dict(physical=miss==0,acquisition=miss==0 and good('new') and good('old'),retention=miss==0 and P['old']['mse']<=A['afferent_augmented']['old']['mse']+.01,protected=miss==0 and maxold<=1e-9 and P['old']['mse']<min(L['old']['mse'],B['afferent_protect']['old']['mse']) and P['new']['mse']<=1.05*min(L['new']['mse'],B['afferent_protect']['new']['mse']))
    return dict(seed=seed,physical_ticks=ticks,physical_missing=miss,late_admitted=late,input_coords=checks,actual_operator_updates=writes,operator_coords=coords,operator_bitwise=bitwise,old_anchor_max_drift=maxold,scores=phase_score,protected_ranks=c['protected_ranks'],gates=gates,qualified=all(gates.values()),scope='matched teacher-free old geometry anchors; no native weight writes or factual authority')
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[evaluate(json.loads(f.read_text())) for f in a.paths];print([(v['seed'],v['gates'],[(k,round(x['old']['mse'],5),round(x['new']['mse'],5)) for k,x in v['scores']['new'].items()]) for v in res]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
