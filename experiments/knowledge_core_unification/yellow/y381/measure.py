import argparse,json,copy
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB
from experiments.knowledge_core_unification.hkb.bound_world import report
from ..y286.bridge import qualified
from ..y276.bank import canonical,digest
from ..y295.native import unpack
from ..y350.relation import world,key,centered,CONTEXT,PLACES
from ..y370.store import Store
from ..y371.gateway import FactorComposition
from ..y379.route import StrictRoute
from .gateway import Gateway
def evaluate(doc):
    c=doc['capture'];m=c['manifest'];seed=m['seed'];body,_,anchors,subjects,_,truth=world(seed);mem=HKB.acquire(body,('sense',),width=256,seed=seed);assert mem.generation==m['memory256'];ac=c['arms']['factor'];base=Store(mem,m['owner']+':factor')
    paired=m['groups']['paired'];held=m['groups']['held'];features={k:{} for k in CONTEXT};pins={k:{} for k in features};source={s:[] for s in subjects};contexts={k:[] for k in CONTEXT}
    def observed(r):
        s,ctx=r['source'],r['context'];k=key(s,ctx);p,ps=qualified(mem,k);assert p==r['proof'] and canonical(ps)==canonical(r['pins'])
        z=r['rows'][r['first']];assert np.any(unpack(z['sources'])>=0);x=centered(unpack(z['lanes']['basal']),seed,'factor',ctx)
        physical=digest(canonical([base._native,k,z['tick'],z['raw']['sha256'],z['sources']['sha256'],z['lanes']['basal']['sha256']]))
        return s,ctx,k,p,ps,z,x,physical
    for r in ac['trainA']:
        s,ctx,k,p,ps,z,x,physical=observed(r);base.admit(k,p,ps,z['tick'],physical,x,expected_root=base.root)
        features[ctx].setdefault(s,[]).append(x);pins[ctx].setdefault(s,[]).append(physical);source[s].append(r['ids']);contexts[ctx].append(r['ids'])
    for ctx,rr in ac['other'].items():
        for r in rr:
            s,ctx,k,p,ps,z,x,physical=observed(r);features[ctx].setdefault(s,[]).append(x);pins[ctx].setdefault(s,[]).append(physical);contexts[ctx].append(r['ids'])
    chart=FactorComposition(mem,base)
    for ctx in ('B','C','D','E'):
        for s in paired:
            ap,aps=qualified(mem,key(s,'A'));bp,bps=qualified(mem,key(s,ctx))
            chart.admit(s,ctx,ap,bp,aps,bps,digest(canonical([pins['A'][s],pins[ctx][s]])),features['A'][s],features[ctx][s],expected_root=chart.root)
    route=StrictRoute(mem,source,contexts);g=Gateway(route,chart,seed);rows=[];expected=[]
    for r in ac['read']:
        s,ctx,k,p,ps,z,x,physical=observed(r)
        # Strip expected source/context keys and all recorded read predictions.
        rows.append({j:r[j] for j in ('ids','proof','pins','rows','first')})
        if ctx=='A':expected.append(base.predict(k,x,base.issue()))
        else:expected.append(chart.predict(s,ctx,x,chart.issue(ctx),capture_proof=p,capture_pins=ps,physical_pin=physical))
    B=g.read_many(rows);np.testing.assert_allclose(B,expected,atol=1e-12,rtol=0.);diff=float(np.max(abs(B-expected)));refused=0
    def deny(f):
        nonlocal refused
        try:f()
        except (ValueError,AssertionError):refused+=1;return
        raise AssertionError('invalid route/receipt accepted')
    wrong={**rows[0],'ids':rows[-1]['ids']};deny(lambda:g.read_many([*rows,wrong]))
    unknown={**rows[0],'ids':[1,2,3]};deny(lambda:g.read_many([*rows,unknown]))
    corrupt=copy.deepcopy(rows[0]);corrupt['rows'][corrupt['first']]['lanes']['basal']['sha256']='bad';deny(lambda:g.read_many([*rows,corrupt]))
    s=held[0];idx=next(i for i,r in enumerate(ac['read']) if r['source']==s and r['context']=='E')
    prior=base.state;body.write(report('obs-E-'+s,'red',s,truth[s,'E'],revision=1,place=PLACES['E']),expected_prior=0)
    deny(lambda:g.read_many(rows));mem=mem.refresh();a=route.refresh(mem);b=chart.refresh(mem)
    assert a['removed_targets']==1 and sum(b['revoked'].values())==0;np.testing.assert_array_equal(base.state,prior)
    deny(lambda:g.read_many(rows));bad=[i for i,r in enumerate(ac['read']) if r['source']==s and r['context']=='E'];assert idx in bad and len(bad)==2
    keep=[i for i in range(len(rows)) if i not in bad];out=g.read_many([rows[i] for i in keep]);np.testing.assert_array_equal(out,B[keep])
    return dict(seed=seed,held=80,coordinates=B.size,retained_coordinates=out.size,max_reference_difference=diff,refusals=refused,qualified=True,new_physical_ticks=0)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[evaluate(json.loads(f.read_text())) for f in a.paths];print(res);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
