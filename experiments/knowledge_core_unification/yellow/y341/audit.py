"""Independent mass-preserving physical basal contrast audit."""
import argparse,json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y286.bridge import qualified
from ..y276.bank import canonical
from ..y295.native import unpack,QUERIES
from ..y313.audit import independent_address,mix,cos
from ..y327.audit import independent_selected
from .native import SEEDS,ARMS,TRAIN,HELD

def q90(x):
    a=sorted(x);i=.9*(len(a)-1);j=int(i);return a[j]+(a[min(j+1,len(a)-1)]-a[j])*(i-j)

def evaluate(doc):
    c=doc['capture'];m=c['manifest'];seed=m['seed'];assert seed in SEEDS and c['physical_ticks']==1168 and c['calibration_ticks']==16 and c['rollback_exact'] and c['no_native_training'] and m['protocol']=='Y341-v1' and m['only_theta']
    w=world(seed+20000,12);a=Memory.acquire(w.body,('sense',),width=256,seed=seed);b=Memory.acquire(w.body,('sense',),width=512,seed=seed)
    assert a.generation==m['memory256'] and b.generation==m['memory512']
    names=np.random.default_rng(seed+734).permutation(tuple(sorted(w.states,key=lambda v:int(v.split('-')[-1])))).tolist();anchors=names[:4];subjects=names[4:];assert anchors==m['anchors'] and subjects==m['subjects'];truth=m['truth']
    for s in names:
        key=(*HOME,'sense','agent',s,'patient');p,pins=qualified(a,key);assert (p,pins)==qualified(b,key)
        assert tuple(truth[s]['key'])==key and truth[s]['proof']==p and canonical(pins)==canonical(truth[s]['pins']);np.testing.assert_array_equal(independent_address(key,None),truth[s]['address'])
    obs={};ticks=checks=0;contrast_counts={};max_mass_error=0.;max_delivered_ratio=0.
    def validate(r,s,t,arm,chosen,clock,cal=False):
        nonlocal ticks,checks,max_mass_error,max_delivered_ratio
        assert r['source']==s and r['address_source']==chosen and r['cue']==t.format(s)
        assert canonical(r['pins'])==canonical(truth[s]['pins']) and canonical(r['address_pins'])==canonical(truth[chosen]['pins'])
        if not cal:assert r['proof']==truth[s]['proof']
        cue=unpack(r['cue_input']).astype(float);x=unpack(r['input']).astype(float);expected=mix(cue,independent_address(truth[s]['key'],None));np.testing.assert_allclose(x,expected.astype('<f4').astype(float),atol=2e-6,rtol=0.);checks+=64
        k=(s,t);v=(r['ids'],r['cue_input']['sha256'],r['input']['sha256'])
        if k in obs:assert obs[k]==v
        else:obs[k]=v
        salt=(TRAIN+HELD).index(t) if arm=='sham' else None;drive=None if cal or arm=='off' else [independent_selected(truth[chosen]['key'],i,salt) for i in range(2)]
        assert r['drive']==drive
        first=None;frames=r['rows'];assert len(frames)==(4 if cal else 8)
        enabled=not cal and arm!='static'
        for i,z in enumerate(frames):
            assert z['tick']==clock+1+i;raw=unpack(z['raw']);q=unpack(z['sources']);assert raw.shape==q.shape==(128,) and np.all((q>=-2)&(q<=1));assert np.array_equal(q==-1,raw==0) and np.count_nonzero(q>=0)==z['current_events']
            lanes={k:unpack(v) for k,v in z['lanes'].items()};assert all(v.shape==(2,128) and np.isfinite(v).all() for v in lanes.values())
            assert z['contrast']==enabled
            before=lanes['basal'];after=lanes['delivered']
            for cid in range(2):
                v=before[cid].astype(float);mass=float(v.sum());assert np.all(v>=0)
                if enabled and mass:
                    h=np.maximum(0.,mass/128+4*(v-mass/128));expected=(h*(mass/float(h.sum()))).astype('<f4')
                else:expected=before[cid]
                np.testing.assert_array_equal(after[cid],expected)
                err=abs(float(after[cid].astype(float).sum())-mass);max_mass_error=max(max_mass_error,err);assert err<=1e-6*max(1.,mass)
                if float(before[cid].max())>0:
                    ratio=float(after[cid].max())/float(before[cid].max());max_delivered_ratio=max(max_delivered_ratio,ratio);assert ratio<=4.+1e-6
                if enabled and cid in z['active']:contrast_counts[arm]=contrast_counts.get(arm,0)+1
            if z['current_events'] and first is None:first=i
        assert first==r['first'];ticks+=len(frames);return None
    gaps=[[],[]];basals=[[],[]]
    for s,r in zip(anchors,m['cal'],strict=True):
        validate(r,s,QUERIES[0],'off',s,m['clock'][1],True);assert r['first'] is not None
        z=r['rows'][r['first']];v=unpack(z['lanes']['voltage']);th=unpack(z['lanes']['threshold']);refr=unpack(z['lanes']['refractory'])
        for cid in z['active']:
            gaps[cid].extend((v[cid]-th[cid])[refr[cid]<=0].astype(float).tolist());basals[cid].extend(unpack(z['lanes']['basal'])[cid][refr[cid]<=0].astype(float).tolist())
    shifts=np.clip([q90(g) for g in gaps],0.,8.).astype('<f4');np.testing.assert_array_equal(shifts,m['shifts']);amp=np.minimum(1.,.1*np.array([np.median(x) for x in basals])).astype('<f4');np.testing.assert_array_equal(amp,m['amplitudes']);assert m['eligible_counts']==list(map(len,gaps))
    result={};missing={}
    def feat(r,l,window):
        if r['first'] is None:return None
        def v(z):
            if l=='mesh':return unpack(z['raw']).astype(float)
            if l=='gap':return (unpack(z['lanes']['voltage']).astype(float)-unpack(z['lanes']['threshold']).astype(float)).reshape(-1)
            return unpack(z['lanes'][l]).astype(float).reshape(-1)
        return v(r['rows'][r['first']]) if window=='first' else np.concatenate([v(z) for z in r['rows']])
    def score(train,reads,l,window):
        protos={}
        for r in train:
            f=feat(r,l,window)
            if f is not None:protos.setdefault(r['source'],[]).append(f)
        decisions=[]
        for r in reads:
            f=feat(r,l,window);pred=None
            if f is not None and len(protos)==len(subjects):
                rank=[]
                for s,vs in protos.items():
                    vals=[cos(f,v) for v in vs];valid=[v for v in vals if v is not None]
                    if valid:rank.append((max(valid),s))
                if len(rank)==len(subjects):
                    rank.sort(reverse=True);pred=rank[0][1] if rank[0][0]-rank[1][0]>1e-10 else None
            decisions.append(dict(expected=r['address_source'],lexical=r['source'],predicted=pred))
        return dict(matches=sum(v['expected']==v['predicted'] for v in decisions),original_matches=sum(v['lexical']==v['predicted'] for v in decisions),refused=sum(v['predicted'] is None for v in decisions),decisions=decisions)
    for arm,ac in c['arms'].items():
        clock=m['clock'][1];expected=[(s,t) for s in subjects for t in TRAIN];assert len(ac['training'])==len(expected)
        for r,(s,t) in zip(ac['training'],expected,strict=True):
            validate(r,s,t,arm,s,clock);clock+=8
        expected=[(s,t) for s in subjects for t in HELD];assert len(ac['read'])==len(expected)
        for r,(s,t) in zip(ac['read'],expected,strict=True):validate(r,s,t,arm,s,clock)
        if arm=='address':
            assert len(ac['swap'])==len(expected)
            for r,(s,t) in zip(ac['swap'],expected,strict=True):validate(r,s,t,arm,subjects[(subjects.index(s)+1)%len(subjects)],clock)
        else:assert not ac['swap']
        missing[arm]=sum(r['first'] is None for k in ('training','read','swap') for r in ac[k])
        result[arm]={k:{l:{window:score(ac['training'],ac[k],l,window) for window in ('first','full')} for l in ('mesh','spikes','gap','basal','delivered')} for k in ('read','swap') if ac[k]}
    assert set(result)==set(ARMS) and ticks==1168
    s=result['address']['read']['mesh']['first'];swap=result['address']['swap']['mesh']['first']
    gate=not any(missing.values()) and s['matches']>=12 and all(s['matches']>result[a]['read']['mesh']['first']['matches'] for a in ('static','off','sham')) and swap['matches']>=9 and swap['matches']>swap['original_matches']
    return dict(seed=seed,physical_ticks=ticks,input_coordinates=checks,physical_missing=missing,contrast_updates=contrast_counts,max_mass_error=max_mass_error,max_delivered_ratio=max_delivered_ratio,scores=result,qualified=gate)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[evaluate(json.loads(f.read_text())) for f in a.paths];print([(v['seed'],v['qualified'],[(k,z['read']['mesh']['first']['matches'],z['read']['spikes']['first']['matches']) for k,z in v['scores'].items()],v['scores']['address']['swap']['mesh']['first']['matches']) for v in res]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
