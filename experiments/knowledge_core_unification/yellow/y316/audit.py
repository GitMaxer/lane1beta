"""Independent key-only temporal provenance and current-event-only identity."""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from ..y276.bank import canonical
from ..y295.native import unpack,QUERIES
from ..y313.audit import independent_address,mix,cos

ARMS=('cue','static','temporal','sham','swap')
def independent_temporal(key,slot,salt):
    raw=sha256(b'Y316-temporal-address-v1\0'+canonical([tuple(key),slot,salt])).digest()
    return np.array([1. if ((raw[j//8]>>(j%8))&1) else -1. for j in range(64)])/8.

def audit(d):
    c=d['capture'];m=c['manifest'];seed=m['seed']
    assert seed in (22301,22303,22307) and c['physical_ticks']==448 and c['no_native_training'] and c['rollback_exact'] and m['protocol']=='Y316-v1'
    w=world(seed+20000,8);body=w.body;a=Memory.acquire(body,('sense',),width=256,seed=seed);b=Memory.acquire(body,('sense',),width=512,seed=seed)
    assert a.generation==m['memory256'] and b.generation==m['memory512']
    names=np.random.default_rng(seed+734).permutation(tuple(sorted(w.states,key=lambda v:int(v.split('-')[-1])))).tolist();assert names==m['names'];truth=m['truth']
    for s in names:
        key=(*HOME,'sense','agent',s,'patient');f=factual(body,_probe(key));assert f.evidence.status=='observed' and canonical(f.evidence.pins)==canonical(truth[s]['pins'])
        np.testing.assert_array_equal(independent_address(key,None),truth[s]['address'])
    obs={};ticks=miss=norevent=recurrence=compares=0
    for arm in ARMS:
        rr=c['arms'][arm];expect=[(s,j) for s in names for j in range(3) if arm!='swap' or j!=0];assert [(r['source'],r['query_index']) for r in rr]==expect
        for r in rr:
            s,j=r['source'],r['query_index'];chosen=names[(names.index(s)+1)%len(names)] if arm=='swap' else s;assert r['address_source']==chosen and r['cue']==QUERIES[j].format(s)
            assert canonical(r['pins'])==canonical(truth[s]['pins']) and canonical(r['address_pins'])==canonical(truth[chosen]['pins'])
            cue=unpack(r['cue_input']).astype(float);x=unpack(r['inputs']).astype(float);assert x.shape==(4,64)
            for t in range(4):
                code=independent_address(truth[chosen]['key'],None) if arm=='static' else independent_temporal(truth[chosen]['key'],t,j if arm=='sham' else None)
                u=cue if arm=='cue' else mix(cue,code)
                np.testing.assert_allclose(x[t],u.astype('<f4').astype(float),atol=2e-6,rtol=0.);compares+=64
            q=(s,j);v=(r['ids'],r['cue_input']['sha256'])
            if q in obs:assert obs[q]==v
            else:obs[q]=v
            z=unpack(r['raw']);n=np.asarray(r['winners']);assert z.shape==(4,128) and n.shape==(4,) and np.all((n>=0)&(n<=128));first=np.flatnonzero(n>0);first=int(first[0]) if len(first) else None;assert first==r['first']
            miss+=int(first is None);ticks+=4;norevent+=int(np.sum(n==0));recurrence+=int(np.sum((n==0)&np.any(z!=0,axis=1)))
    def feat(r,kind):
        if kind=='input':return unpack(r['inputs']).astype(float).reshape(-1)
        if r['first'] is None:return None
        z=unpack(r['raw']).astype(float)
        return (z if kind=='full' else z*(np.asarray(r['winners'])[:,None]>0)).reshape(-1)
    def score(arm,kind):
        rr=c['arms'][arm];protos={r['source']:feat(r,kind) for r in c['arms']['temporal' if arm=='swap' else arm] if r['query_index']==0};matches=original_matches=refused=0;decisions=[]
        for r in rr:
            if r['query_index']==0:continue
            x=feat(r,kind)
            if x is None or any(v is None for v in protos.values()):p=None
            else:
                vals=[(cos(x,q),s) for s,q in protos.items()]
                if any(a is None for a,_ in vals):p=None
                else:
                    vals.sort(reverse=True);p=vals[0][1] if vals[0][0]-vals[1][0]>1e-10 else None
            expected=r['address_source'] if arm=='swap' else r['source'];matches+=int(p==expected);original_matches+=int(p==r['source']);refused+=int(p is None);decisions.append(dict(source=r['source'],expected=expected,predicted=p,query_index=r['query_index']))
        return dict(held_matches=matches,original_matches=original_matches,refused=refused,total=len(decisions),decisions=decisions)
    assert ticks==448
    result={arm:{kind:score(arm,kind) for kind in ('input','full','event_only')} for arm in ARMS};t=result['temporal']['event_only'];s=result['swap']['event_only']
    gate=miss==0 and t['held_matches']>=12 and all(t['held_matches']>result[a]['event_only']['held_matches'] for a in ('cue','sham','static')) and s['held_matches']>=9 and s['held_matches']>s['original_matches']
    return dict(seed=seed,physical_ticks=ticks,physical_missing=miss,zero_current_event_ticks=norevent,nonzero_raw_zero_current_event_ticks=recurrence,input_coordinate_checks=compares,results=result,qualified=gate)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[audit(json.loads(f.read_text())) for f in a.paths];print([(v['seed'],v['qualified'],[(k,z['event_only']['held_matches']) for k,z in v['results'].items()]) for v in res]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
