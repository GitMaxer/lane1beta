import argparse,json
from pathlib import Path
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,report
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB
from ..y286.bridge import qualified
from .resolver import Resolver
from ..y373.resolver import places

def evaluate(doc):
    c=doc['capture'];m=c['manifest'];seed=m['seed'];names=m['subjects'];arm='address' if 'address' in c['arms'] else 'static';a=c['arms'][arm];w=world(seed+20000,len(names)+4);mem=HKB.acquire(w.body,('sense',),width=256,seed=seed);assert mem.generation==m['memory256']
    keys={s:(*HOME,'sense','agent',s,'patient') for s in names};train={k:[] for k in keys.values()}
    for part in ('old','new'):
        for r in a['phases'][part]['training']:
            s=r['source'];p,ps=qualified(mem,keys[s]);assert p==r['proof'];train[keys[s]].append(r['ids'])
    model=Resolver(mem,train);stats=dict(signatures=len(model._signatures),covered_sources=len({s.key for s in model._signatures}),correct=0,wrong=0,refused=0,unknown_accept=0,leave_key_out_accept=0,ambiguous_accept=0,boundary_accept=0)
    held=a['phases']['new']['read']
    for i,r in enumerate(held):
        s=r['source'];t=tuple(r['ids']);v=model.route(t)
        if v is None:stats['refused']+=1
        elif v[0]==keys[s]:
            assert v[1]==r['proof'];stats['correct']+=1
        else:stats['wrong']+=1
        stats['leave_key_out_accept']+=int(model.route(t,exclude=keys[s]) is not None)
        other=next(j for j in held if j['source']!=s)
        stats['ambiguous_accept']+=int(model.route(t+tuple(other['ids'])) is not None)
        for sig in model._signatures:
            if sig.key!=keys[s]:continue
            for j in places(t,sig.span):
                stop=j+len(sig.span)
                # Native ID outside all learned boundary values, synthetic corrupt suffix.
                bad=2**31-1
                stats['boundary_accept']+=int(model.route(t[:stop]+(bad,)+t[stop:]) is not None)
    for r in m['cal']:stats['unknown_accept']+=int(model.route(r['ids']) is not None)
    s=names[-1];r=next(r for r in held if r['source']==s);before=len(model._signatures);w.body.write(report('obs-'+s,'red',s,w.states[s],revision=1),expected_prior=0)
    refused=False
    try:model.route(r['ids'])
    except ValueError:refused=True
    assert refused;mem=mem.refresh();revoked=model.refresh(mem);assert model.route(r['ids']) is None
    other=next(x for x in held if x['source']!=s);unchanged=model.route(other['ids'])
    gates=dict(known=stats['correct']>=.95*len(held) and stats['wrong']==0,unknown=stats['unknown_accept']==0 and stats['leave_key_out_accept']==0,
        ambiguity=stats['ambiguous_accept']==0 and stats['boundary_accept']==0,revision=revoked>0 and unchanged is not None and unchanged[0]==keys[other['source']])
    return dict(seed=seed,arm=arm,known=len(held),unknown=len(m['cal']),stats=stats,revision_revoked=revoked,retained=len(model._signatures),gates=gates,qualified=all(gates.values()),new_physical_ticks=0)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[evaluate(json.loads(f.read_text())) for f in a.paths];print(res);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
