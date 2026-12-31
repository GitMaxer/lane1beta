"""Independent source-address provenance and held physical observability verification."""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from ..y276.bank import canonical
from ..y295.native import unpack,QUERIES
ARMS=('cue','address','sham','swap')
def independent_address(key,salt):
    raw=sha256(b'Y313-address-v1\0'+canonical([tuple(key),salt])).digest()
    bits=[(raw[j//8]>>(j%8))&1 for j in range(64)]
    return np.array([1. if x else -1. for x in bits])/8.
def mix(cue,address):
    n=np.linalg.norm(cue);u=cue/n;v=address-u*(address@u);v/=np.linalg.norm(v)
    return n*(np.sqrt(1-.75**2)*u+.75*v)
def cos(a,b):
    v=float(np.linalg.norm(a)*np.linalg.norm(b));return float(a@b/v) if v>1e-20 else None
def audit(d):
    c=d['capture'];m=c['manifest'];seed=m['seed'];assert seed in (22201,22203,22207) and c['physical_ticks']==352 and c['no_native_training'] and c['rollback_exact']
    w=world(seed+20000,8);body=w.body;a=Memory.acquire(body,('sense',),width=256,seed=seed);b=Memory.acquire(body,('sense',),width=512,seed=seed)
    assert a.generation==m['memory256'] and b.generation==m['memory512']
    names=np.random.default_rng(seed+734).permutation(tuple(sorted(w.states,key=lambda v:int(v.split('-')[-1])))).tolist();assert names==m['names'];truth=m['truth']
    for s in names:
        key=(*HOME,'sense','agent',s,'patient');f=factual(body,_probe(key));assert f.evidence.status=='observed' and canonical(f.evidence.pins)==canonical(truth[s]['pins'])
        np.testing.assert_array_equal(independent_address(key,None),truth[s]['address'])
    obs={};native_rows=0;miss=0;compares=0
    for arm in ARMS:
        rr=c['arms'][arm];expect=[(s,j) for s in names for j in range(3) if arm!='swap' or j!=0];assert [(r['source'],r['query_index']) for r in rr]==expect
        for r in rr:
            s,j=r['source'],r['query_index'];chosen=names[(names.index(s)+1)%len(names)] if arm=='swap' else s;assert r['address_source']==chosen and r['cue']==QUERIES[j].format(s)
            assert canonical(r['pins'])==canonical(truth[s]['pins']) and canonical(r['address_pins'])==canonical(truth[chosen]['pins'])
            cue=unpack(r['cue_input']).astype(float);x=unpack(r['input']).astype(float);u=cue if arm=='cue' else mix(cue,independent_address(truth[chosen]['key'],j if arm=='sham' else None))
            np.testing.assert_allclose(x,u.astype('<f4').astype(float),atol=2e-6,rtol=0.);compares+=64
            q=(s,j);v=(r['ids'],r['cue_input']['sha256'])
            if q in obs:assert obs[q]==v
            else:obs[q]=v
            z=unpack(r['raw']);n=np.asarray(r['winners']);assert z.shape==(4,128) and n.shape==(4,) and np.all((n>=0)&(n<=128));first=np.flatnonzero(n>0);first=int(first[0]) if len(first) else None;assert first==r['first']
            miss+=int(first is None);native_rows+=4
    def feat(r,kind):
        if kind=='input':return unpack(r['input']).astype(float)
        return None if r['first'] is None else unpack(r['raw'])[r['first']].astype(float)
    def score(arm,kind):
        rr=c['arms'][arm];protos={r['source']:feat(r,kind) for r in c['arms']['address' if arm=='swap' else arm] if r['query_index']==0};matches=original_matches=refused=0;decisions=[];same=[];different=[];collisions=0
        for r in rr:
            if r['query_index']==0:continue
            x=feat(r,kind)
            if x is None or any(v is None for v in protos.values()):p=None
            else:
                v=[(cos(x,q),s) for s,q in protos.items()]
                if any(a is None for a,_ in v):p=None
                else:
                    v.sort(reverse=True);p=v[0][1] if v[0][0]-v[1][0]>1e-10 else None
            expected=r['address_source'] if arm=='swap' else r['source'];matches+=int(p==expected);original_matches+=int(p==r['source']);refused+=int(p is None);decisions.append(dict(source=r['source'],expected=expected,predicted=p,query_index=r['query_index']))
            if x is not None and protos[r['source']] is not None:
                v=cos(x,protos[r['source']])
                if v is not None:same.append(v)
        for j in range(3):
            values=[feat(r,kind) for r in rr if r['query_index']==j]
            for i,a in enumerate(values):
                if a is None:continue
                for b in values[i+1:]:
                    if b is None:continue
                    collisions+=int(np.array_equal(a,b));v=cos(a,b)
                    if v is not None:different.append(v)
        return dict(held_matches=matches,original_matches=original_matches,refused=refused,total=len(decisions),same_source_paraphrase_cosine=float(np.mean(same)) if same else None,cross_source_same_template_cosine=float(np.mean(different)) if different else None,cross_source_exact_collisions=collisions,decisions=decisions)
    assert native_rows==352
    result={arm:{kind:score(arm,kind) for kind in ('input','mesh')} for arm in ARMS};t=result['address']['mesh'];s=result['swap']['mesh']
    gate=miss==0 and t['held_matches']>=12 and all(t['held_matches']>result[a]['mesh']['held_matches'] for a in ('cue','sham')) and s['held_matches']>=9 and s['held_matches']>s['original_matches']
    return dict(seed=seed,physical_ticks=native_rows,physical_missing=miss,input_coordinate_checks=compares,results=result,qualified=gate)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[audit(json.loads(f.read_text())) for f in a.paths];print([(v['seed'],v['qualified'],[(k,z['mesh']['held_matches']) for k,z in v['results'].items()]) for v in res]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
