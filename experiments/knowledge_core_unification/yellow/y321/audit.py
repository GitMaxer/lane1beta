"""Independent key-only provenance, physical event and matched operating-point audit."""
import argparse,json,collections
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from ..y276.bank import canonical
from ..y295.native import unpack,QUERIES
from ..y313.audit import independent_address,mix,cos,ARMS
MODES=('settled','released')
def audit(d):
    c=d['capture'];m=c['manifest'];seed=m['seed'];assert seed in (22401,22403,22407) and c['physical_ticks']==720 and c['prelude_ticks']==16 and c['no_native_training'] and c['rollback_exact'] and m['protocol']=='Y321-v1' and m['release_only_theta']
    assert m['clock']==[m['base_clock'][0]+16,m['base_clock'][1]+16] and len(m['prelude'])==16
    for i,r in enumerate(m['prelude']):
        assert r['tick']==m['base_clock'][1]+i+1 and 0<=r['spikes']<=256 and 0<=r['winners']<=128 and unpack(r['raw']).shape==(128,) and np.isfinite(r['theta']+r['theta_base']).all()
    report=m['release_report'];assert report['applied'] and report['neuron_pools']==2 and report['neurons']==256 and report['mechanism']=='theta_copied_from_theta_base_at_new_stimulus_boundary'
    w=world(seed+20000,8);body=w.body;a=Memory.acquire(body,('sense',),width=256,seed=seed);b=Memory.acquire(body,('sense',),width=512,seed=seed)
    assert a.generation==m['memory256'] and b.generation==m['memory512']
    names=np.random.default_rng(seed+734).permutation(tuple(sorted(w.states,key=lambda v:int(v.split('-')[-1])))).tolist();assert names==m['names'];truth=m['truth']
    for s in names:
        key=(*HOME,'sense','agent',s,'patient');f=factual(body,_probe(key));assert f.evidence.status=='observed' and canonical(f.evidence.pins)==canonical(truth[s]['pins'])
        np.testing.assert_array_equal(independent_address(key,None),truth[s]['address'])
    obs={};ticks=miss=0;counts={};checks=0
    for mode in MODES:
        counts[mode]={}
        for arm in ARMS:
            rr=c['modes'][mode][arm];expect=[(s,j) for s in names for j in range(3) if arm!='swap' or j!=0];assert [(r['source'],r['query_index']) for r in rr]==expect
            cnt=dict(missing=0,raw_carry=0,first_winners=[],first_spikes=[]);counts[mode][arm]=cnt
            for r in rr:
                s,j=r['source'],r['query_index'];chosen=names[(names.index(s)+1)%len(names)] if arm=='swap' else s;assert r['address_source']==chosen and r['cue']==QUERIES[j].format(s)
                assert canonical(r['pins'])==canonical(truth[s]['pins']) and canonical(r['address_pins'])==canonical(truth[chosen]['pins'])
                cue=unpack(r['cue_input']).astype(float);x=unpack(r['input']).astype(float);u=cue if arm=='cue' else mix(cue,independent_address(truth[chosen]['key'],j if arm=='sham' else None))
                np.testing.assert_allclose(x,u.astype('<f4').astype(float),atol=2e-6,rtol=0.);checks+=64
                key=(arm,s,j);v=(r['ids'],r['cue_input']['sha256'],r['input']['sha256'])
                if key in obs:assert obs[key]==v
                else:obs[key]=v
                z=unpack(r['raw']);src=unpack(r['sources']);n=np.asarray(r['winners']);sp=np.asarray(r['spikes'])
                assert z.shape==src.shape==(4,128) and n.shape==sp.shape==(4,) and np.all((src>=-2)&(src<=1)) and np.all((sp>=0)&(sp<=256))
                np.testing.assert_array_equal(np.sum(src>=0,axis=1),n);np.testing.assert_array_equal(src==-1,z==0)
                hit=np.flatnonzero(n>0);first=int(hit[0]) if len(hit) else None;assert first==r['first']
                cnt['missing']+=int(first is None);miss+=int(first is None);ticks+=4
                cnt['raw_carry']+=int(np.sum((n==0)&np.any(z!=0,axis=1)))
                if first is not None:cnt['first_winners'].append(int(n[first]));cnt['first_spikes'].append(int(sp[first]))
    def feat(r,kind):
        if kind=='input':return unpack(r['input']).astype(float)
        if r['first'] is None:return None
        a=unpack(r['raw']).astype(float)
        return a[r['first']] if kind=='first' else a.reshape(-1)
    def score(mode,arm,kind):
        rr=c['modes'][mode][arm];protos={r['source']:feat(r,kind) for r in c['modes'][mode]['address' if arm=='swap' else arm] if r['query_index']==0}
        decisions=[]
        for r in rr:
            if r['query_index']==0:continue
            x=feat(r,kind);p=None
            if x is not None and all(v is not None for v in protos.values()):
                vals=[(cos(x,q),s) for s,q in protos.items()]
                if all(a is not None for a,_ in vals):
                    vals.sort(reverse=True);p=vals[0][1] if vals[0][0]-vals[1][0]>1e-10 else None
            expected=r['address_source'] if arm=='swap' else r['source'];decisions.append(dict(source=r['source'],expected=expected,query_index=r['query_index'],predicted=p))
        return dict(matches=sum(v['expected']==v['predicted'] for v in decisions),original_matches=sum(v['source']==v['predicted'] for v in decisions),refused=sum(v['predicted'] is None for v in decisions),total=16,decisions=decisions)
    assert ticks==704
    results={m0:{arm:{kind:score(m0,arm,kind) for kind in ('input','first','full')} for arm in ARMS} for m0 in MODES}
    q=results['released'];b=results['settled'];v=q['address']['first']['matches'];s=q['swap']['first']
    gate=miss==0 and v>=12 and all(v>q[a]['first']['matches'] for a in ('cue','sham')) and v>b['address']['first']['matches'] and s['matches']>=9 and s['matches']>s['original_matches'] and s['matches']>=b['swap']['first']['matches']
    return dict(seed=seed,physical_ticks=720,prelude_ticks=16,query_ticks=704,input_coordinate_checks=checks,physical_missing=miss,release_report=report,prelude=m['prelude'],counts=counts,results=results,qualified=gate)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[audit(json.loads(f.read_text())) for f in a.paths];print([(v['seed'],v['qualified'],[(m,[(k,z['first']['matches'],z['full']['matches']) for k,z in y.items()]) for m,y in v['results'].items()]) for v in res]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
