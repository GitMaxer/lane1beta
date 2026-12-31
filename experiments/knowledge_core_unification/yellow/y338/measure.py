"""Actual event lifecycle and full counterfactual M rebuild parity."""
import argparse,json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,report
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.hkb.joint import factual
from ..y286.bridge import qualified
from ..y250.readout import target
from ..y276.bank import canonical,digest
from ..y295.native import unpack
from ..y332.geometry import feature,old_span
from ..y334.secant import step
from .gateway import CurrentM
def observed(doc):
    c=doc['capture'];m=c['manifest'];seed=m['seed'];subjects=m['subjects'];w=world(seed+20000,len(subjects)+4);mem=HKB.acquire(w.body,('sense',),width=256,seed=seed);assert mem.generation==m['memory256'];ac=c['arms']['address'];native=m['owner']+':address';g=CurrentM(mem,native);events=[];reads=[]
    def feat(r):
        if r['first'] is None:return None,None
        z=r['rows'][r['first']];assert z['current_events']>0;return feature(unpack(z['lanes']['basal']),'centered'),z
    for part in ('old','new'):
        ph=ac['phases'][part]
        for r in ph['training']:
            x,z=feat(r)
            if x is None:continue
            k=tuple(m['truth'][r['source']]['key']);p,pins=qualified(mem,k)
            assert p==r['proof'] and canonical(pins)==canonical(r['pins'])
            physical=digest(canonical([native,k,z['tick'],z['raw']['sha256'],z['sources']['sha256'],z['lanes']['basal']['sha256']]))
            y=target(factual(w.body,_probe(k)).paired);g.admit(k,p,pins,z['tick'],physical,x,expected_root=g.root);events.append(dict(source=r['source'],key=k,proof=p,tick=z['tick'],physical=physical,x=x,y=y))
    for r in ac['phases']['new']['read']:
        x,z=feat(r)
        if x is not None:reads.append((r['source'],tuple(m['truth'][r['source']]['key']),x))
    def rebuild(es):
        M=np.zeros((256,32));rows=[]
        for e in es:M,_=step(M,e['x'],e['y'],old_span(rows,256),2);rows.append(e['x'])
        return M
    original=g.state;np.testing.assert_array_equal(original,rebuild(events))
    if m['protocol']=='Y333-v1':np.testing.assert_array_equal(original,unpack(ac['phases']['new']['operators']['basal_all2']))
    prev_plan=g.issue();pred0={s:[] for s in subjects}
    for s,k,x in reads:pred0[s].append(g.predict(k,x,prev_plan))
    def refused(f):
        try:f()
        except (ValueError,AssertionError):return True
        raise AssertionError('stale/withdrawn accepted')
    def key(s):return tuple(m['truth'][s]['key'])
    actions=[];removed=set();refusals=0;parity=0
    for kind,s in (('unrelated_revision',m['anchors'][0]),('withdraw_late',subjects[-1]),('same_value_revision',subjects[-2]),('withdraw_early',subjects[0])):
        if kind in ('unrelated_revision','same_value_revision'):
            w.body.write(report('obs-'+s,'red',s,w.states[s],revision=1),expected_prior=0)
        else:w.body.revoke(w.receipts[s][0])
        refusals+=int(refused(lambda:g.predict(reads[0][1],reads[0][2],prev_plan)))
        mem=mem.refresh()
        if kind!='unrelated_revision':removed.add(s)
        rr=g.refresh(mem);keep=[e for e in events if e['source'] not in removed];ref=rebuild(keep);actual=g.state;np.testing.assert_array_equal(actual.view('<u8'),ref.view('<u8'));parity+=actual.size
        refusals+=int(refused(lambda:g.predict(reads[0][1],reads[0][2],prev_plan)));plan=g.issue();changed=0;coords=0;error0=[];error1=[]
        for src,k,x in reads:
            if src in removed:
                refusals+=int(refused(lambda:g.predict(k,x,plan)));continue
            v=g.predict(k,x,plan);np.testing.assert_array_equal(v,x@ref);coords+=len(v);changed+=int(not np.array_equal(v,x@original))
            y=next(e['y'] for e in events if e['source']==src);error0.append(float(np.mean((x@original-y)**2)));error1.append(float(np.mean((v-y)**2)))
        assert rr['retained']==len(keep) and rr['replayed']<=len(keep)
        if kind=='unrelated_revision':assert rr['replayed']==rr['revoked_events']==changed==0;np.testing.assert_array_equal(actual,original)
        actions.append(dict(kind=kind,source=s,**rr,full_rebuild_events=len(keep),changed_retained_queries=changed,retained_prediction_coords=coords,original_retained_mse=float(np.mean(error0)),counterfactual_retained_mse=float(np.mean(error1))));prev_plan=plan
    assert len(removed)==3
    return dict(seed=seed,admissions=len(events),new_physical_ticks=0,operator_bitwise_coords=parity,refusals=refusals,actions=actions)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[observed(json.loads(f.read_text())) for f in a.paths];print([(v['seed'],v['admissions'],v['refusals'],[(x['kind'],x['revoked_events'],x['prefix_reused'],x['replayed'],x['full_rebuild_events']) for x in v['actions']]) for v in res]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
