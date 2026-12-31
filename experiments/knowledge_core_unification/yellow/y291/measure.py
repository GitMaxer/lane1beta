import argparse,json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,report
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y268.audit import decode
from ..y286.bridge import qualified
from ..y286.measure import reject
from ..y276.bank import canonical,digest
from ..y279.identify import collect
from .qualified_archive import Archive

def run(path):
    d=json.loads(path.read_text());c=d['capture'];seed=c['seed'];_,checks=collect(d);assert not checks['refused']
    w=world(seed+20000,36);body=w.body;m=Memory.acquire(body,('sense',),width=256,seed=seed);large=Memory.acquire(body,('sense',),width=512,seed=seed)
    assert c['memory256']==m.generation and c['memory512']==large.generation
    arc=Archive(m,c['owner_pin'],c['encoder']['sha256']);groups={}
    for r in c['rows']:groups.setdefault(r['source'],[]).append(r)
    names=list(groups);outside=names[-1];targets=names[:-1];allrows={};proofs={};checks=0
    for s in targets:
        key=(*HOME,'sense','agent',s,'patient');p,pins=qualified(m,key);q,other=qualified(large,key)
        assert p==q and canonical(pins)==canonical(other);items=[]
        for r in groups[s]:
            assert canonical(r['pins'])==canonical(pins)
            meta=dict(owner=c['owner_pin'],source=s,encoder=c['encoder']['sha256'],clock=c['clock'],split=r['split'],cue=r['cue'],gains=r['gains'],sign=r['sign'],pins=r['pins'])
            a,b,winners=decode(r['raw']),decode(r['vectors']),np.array(r['winners'],dtype='u1')
            pin=digest(canonical([meta,r['raw']['sha256'],r['vectors']['sha256'],r['winners']]))
            items.append((meta,a,b,winners,pin))
        ids=arc.admit(key,0,p,pins,items,expected_root=arc.root);proofs[s]=(key,p,pins,items)
        allrows[s]=[(key,i,a,b,z) for i,(_,a,b,z,_) in zip(ids,items,strict=True)]
    def query(sources,plan):
        requests=[];exact=[]
        for s in sources:
            for k,i,a,b,z in allrows[s]:
                for t in range(len(z)):requests.append((k,i,t));exact.append((a[t],b[t],z[t]))
        out=arc.read(requests,plan);coords=carried=0
        for o,(a,b,z) in zip(out,exact,strict=True):
            np.testing.assert_array_equal(o.raw.view('<u4'),a.view('<u4'));np.testing.assert_array_equal(o.gated.view('<u4'),b.view('<u4'))
            assert o.winners==z and not o.new_fact_authority
            assert o.kind==('zonal_observation' if z else ('recurrent_only' if np.any(a!=0) else 'raw_silence'))
            coords+=384;carried+=int(o.kind=='recurrent_only')
        return coords,carried
    def req(s):
        k,i,*_=allrows[s][0];return [(k,i,0)]
    plan=arc.issue();coords,carry=query(targets,plan);prior_root=arc.root
    body.revoke(w.receipts[outside][0]);checks+=reject(lambda:arc.read(req(targets[0]),plan));m=m.refresh();ref=arc.refresh(m)
    assert ref['revoked']==0 and arc.root==prior_root
    checks+=reject(lambda:arc.read(req(targets[0]),plan));plan=arc.issue();pcoords,pcarry=query(targets,plan);assert (coords,carry)==(pcoords,pcarry)
    removed=targets[0];body.revoke(w.receipts[removed][0]);m=m.refresh();ref2=arc.refresh(m);assert ref2['revoked']==1
    checks+=reject(lambda:arc.read(req(targets[1]),plan));plan=arc.issue();checks+=reject(lambda:arc.read(req(removed),plan))
    k,p,pins,items=proofs[removed];checks+=reject(lambda:arc.admit(k,1,p,pins,items,expected_root=arc.root))
    post,postcarry=query(targets[1:],plan)
    revised=targets[1];body.write(report('obs-'+revised,'red',revised,w.states[revised],revision=1),expected_prior=0);m=m.refresh();ref3=arc.refresh(m);assert ref3['revoked']==1
    checks+=reject(lambda:arc.read(req(targets[2]),plan));plan=arc.issue();checks+=reject(lambda:arc.read(req(revised),plan))
    k,p,pins,items=proofs[revised];checks+=reject(lambda:arc.admit(k,1,p,pins,items,expected_root=arc.root))
    final,finalcarry=query(targets[2:],plan)
    return dict(seed=seed,admitted_sources=len(targets),records=sum(len(allrows[s]) for s in targets),initial_coords=coords,initial_carry=carry,
                unrelated_coords=pcoords,withdrawal_preserved_coords=post,revision_preserved_coords=final,final_carry=finalcarry,
                stale_refused=checks,rechecks=[ref['rechecked'],ref2['rechecked'],ref3['rechecked']])

def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[run(v) for v in a.paths];print(res);a.out.write_text(json.dumps(res,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
