"""Independent sparse native role-key dose and source-identity qualification."""
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from ..y276.bank import canonical
from ..y295.native import unpack,QUERIES
from ..y313.audit import independent_address,mix,cos
ARMS=('off','address','sham','swap')
MODES=('shifted',)
def independent_selected(key,zone,salt):
    ranks=[(sha256(b'Y327-basal-key-v1\0'+canonical([tuple(key),zone,j,salt])).digest(),j) for j in range(128)]
    return [j for _,j in sorted(ranks)[:8]]

def audit(doc):
    c=doc['capture'];m=c['manifest'];seed=m['seed'];assert seed in (22801,22803,22807) and c['physical_ticks']==368 and c['calibration_ticks']==16 and c['rollback_exact'] and c['no_native_training'] and m['protocol']=='Y327-v1' and m['only_theta']
    w=world(seed+20000,12);body=w.body;a=Memory.acquire(body,('sense',),width=256,seed=seed);b=Memory.acquire(body,('sense',),width=512,seed=seed)
    assert a.generation==m['memory256'] and b.generation==m['memory512']
    names=np.random.default_rng(seed+734).permutation(tuple(sorted(w.states,key=lambda v:int(v.split('-')[-1])))).tolist();anchors=names[:4];subjects=names[4:];assert anchors==m['anchors'] and subjects==m['subjects'];truth=m['truth']
    for s in names:
        key=(*HOME,'sense','agent',s,'patient');f=factual(body,_probe(key));assert f.evidence.status=='observed' and canonical(f.evidence.pins)==canonical(truth[s]['pins'])
        np.testing.assert_array_equal(independent_address(key,None),truth[s]['address'])
    obs={};ticks=miss=0;checks=0
    def validate(r,arm,s,j,chosen,cal=False):
        nonlocal ticks,miss,checks
        assert r['source']==s and r['query_index']==j and r['address_source']==chosen and r['cue']==QUERIES[j].format(s)
        assert canonical(r['pins'])==canonical(truth[s]['pins']) and canonical(r['address_pins'])==canonical(truth[chosen]['pins'])
        cue=unpack(r['cue_input']).astype(float);x=unpack(r['input']).astype(float);v=mix(cue,independent_address(truth[s]['key'],None))
        expected_drive=None if cal or arm=='off' else [independent_selected(truth[chosen]['key'],i,j if arm=='sham' else None) for i in range(2)]
        assert r['drive']==expected_drive
        np.testing.assert_allclose(x,v.astype('<f4').astype(float),atol=2e-6,rtol=0.);checks+=64
        k=(s,j,arm,chosen);v0=(r['ids'],r['cue_input']['sha256'],r['input']['sha256'])
        if k in obs:assert obs[k]==v0
        else:obs[k]=v0
        first=None
        assert len(r['rows'])==4
        for i,z in enumerate(r['rows']):
            assert z['tick']==m['clock'][1]+i+1
            q=unpack(z['sources']);raw=unpack(z['raw']);assert q.shape==raw.shape==(128,) and np.all((q>=-2)&(q<=1))
            assert np.array_equal(q==-1,raw==0) and np.count_nonzero(q>=0)==z['current_events']
            for v1 in z['lanes'].values():assert unpack(v1).shape==(2,128) and np.isfinite(unpack(v1)).all()
            if z['current_events'] and first is None:first=i
        assert first==r['first'];ticks+=4;miss+=int(first is None)
    gaps=[[],[]];basals=[[],[]]
    assert len(m['cal'])==4
    for s,r in zip(anchors,m['cal'],strict=True):
        validate(r,'address',s,0,s,True);assert r['first'] is not None
        z=r['rows'][r['first']];v=unpack(z['lanes']['voltage']);th=unpack(z['lanes']['threshold']);refr=unpack(z['lanes']['refractory'])
        for cid in z['active']:
            gaps[cid].extend((v[cid]-th[cid])[refr[cid]<=0].astype(float).tolist());basals[cid].extend(unpack(z['lanes']['basal'])[cid][refr[cid]<=0].astype(float).tolist())
    assert m['eligible_counts']==list(map(len,gaps))
    def q90(x):
        a=sorted(x);i=.9*(len(a)-1);j=int(i);return a[j]+(a[min(j+1,len(a)-1)]-a[j])*(i-j)
    shifts=np.clip([q90(g) for g in gaps],0.,8.).astype('<f4')
    np.testing.assert_array_equal(shifts,m['shifts']); amplitudes=np.minimum(1.,.1*np.array([np.median(a) for a in basals])).astype('<f4');np.testing.assert_array_equal(amplitudes,m['amplitudes']);assert np.all(amplitudes>0)
    counts={}
    for mode in MODES:
        counts[mode]={}
        for arm in ARMS:
            rr=c['modes'][mode][arm];expected=[(s,j) for s in subjects for j in range(3) if arm!='swap' or j!=0]
            assert [(r['source'],r['query_index']) for r in rr]==expected
            cnt=dict(missing=0,raw_carry=0,first_winners=[],first_spikes=[]);counts[mode][arm]=cnt
            for r,(s,j) in zip(rr,expected,strict=True):
                chosen=subjects[(subjects.index(s)+1)%len(subjects)] if arm=='swap' else s
                validate(r,arm,s,j,chosen)
                cnt['missing']+=int(r['first'] is None)
                for z in r['rows']:cnt['raw_carry']+=int(not z['current_events'] and np.any(unpack(z['raw'])!=0))
                if r['first'] is not None:
                    z=r['rows'][r['first']];cnt['first_winners'].append(z['current_events']);cnt['first_spikes'].append(int(np.sum(unpack(z['lanes']['spikes']))))
    def feat(r,lane,window):
        if lane=='input':return unpack(r['input']).astype(float)
        if r['first'] is None:return None
        def v(z):
            if lane=='gap':return (unpack(z['lanes']['voltage']).astype(float)-unpack(z['lanes']['threshold']).astype(float)).reshape(-1)
            if lane=='spikes':return unpack(z['lanes']['spikes']).astype(float).reshape(-1)
            return unpack(z['raw']).astype(float)
        return v(r['rows'][r['first']]) if window=='first' else np.concatenate([v(z) for z in r['rows']])
    def score(mode,arm,lane,window):
        rr=c['modes'][mode][arm];protos={r['source']:feat(r,lane,window) for r in c['modes'][mode]['address' if arm=='swap' else arm] if r['query_index']==0};decisions=[]
        for r in rr:
            if r['query_index']==0:continue
            u=feat(r,lane,window);pred=None
            if u is not None and all(x is not None for x in protos.values()):
                a=[(cos(u,v),s) for s,v in protos.items()]
                if all(t is not None for t,_ in a):
                    a.sort(reverse=True);pred=a[0][1] if a[0][0]-a[1][0]>1e-10 else None
            expected=r['address_source'] if arm=='swap' else r['source'];decisions.append(dict(source=r['source'],expected=expected,predicted=pred))
        return dict(matches=sum(v['expected']==v['predicted'] for v in decisions),original_matches=sum(v['source']==v['predicted'] for v in decisions),refused=sum(v['predicted'] is None for v in decisions),decisions=decisions)
    assert ticks==368
    scores={mode:{arm:{lane:{window:score(mode,arm,lane,window) for window in ('first','full')} for lane in ('input','gap','spikes','mesh')} for arm in ARMS} for mode in MODES}
    q=scores['shifted'];v=q['address']['mesh']['first']['matches'];s=q['swap']['mesh']['first']
    gate=miss==0 and v>=12 and all(v>q[a]['mesh']['first']['matches'] for a in ('off','sham')) and s['matches']>=9 and s['matches']>s['original_matches']
    return dict(seed=seed,physical_ticks=ticks,input_checks=checks,physical_missing=miss,shifts=shifts.tolist(),amplitudes=amplitudes.tolist(),eligible_counts=m['eligible_counts'],counts=counts,scores=scores,qualified=gate)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[audit(json.loads(f.read_text())) for f in a.paths];print([(v['seed'],v['qualified'],v['shifts'],[(m,[(k,y['mesh']['first']['matches'],y['spikes']['first']['matches']) for k,y in z.items()]) for m,z in v['scores'].items()]) for v in res]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
