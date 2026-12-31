import argparse,json
from pathlib import Path
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB
from experiments.knowledge_core_unification.hkb.bound_world import report
from ..y286.bridge import qualified
from ..y350.relation import world,key,CONTEXT,PLACES
from .resolver import Route,places

def evaluate(doc):
    c=doc['capture'];m=c['manifest'];seed=m['seed'];body,_,anchors,subjects,_,truth=world(seed);mem=HKB.acquire(body,('sense',),width=256,seed=seed);assert mem.generation==m['memory256'];ac=c['arms']['factor']
    source={s:[] for s in subjects};context={k:[] for k in CONTEXT}
    for r in ac['trainA']:
        s=r['source'];p,_=qualified(mem,key(s,'A'));assert p==r['proof'];source[s].append(r['ids']);context['A'].append(r['ids'])
    for ctx,rr in ac['other'].items():
        for r in rr:context[ctx].append(r['ids'])
    g=Route(mem,source,context);stats=dict(correct=0,wrong=0,refused=0,missing_context_accept=0,ambiguous_context_accept=0,ambiguous_source_accept=0,unknown_accept=0)
    held=ac['read']
    for r in held:
        s,ctx=r['source'],r['context'];v=g.route(r['ids'])
        if v is None:stats['refused']+=1
        elif v[0]==key(s,ctx):
            assert v[1]==r['proof'];stats['correct']+=1
        else:stats['wrong']+=1
        t=tuple(r['ids'])
        for sig in g._contexts:
            if sig.ctx!=ctx:continue
            for i in places(t,sig.span):
                stats['missing_context_accept']+=int(g.route(t[:i]+t[i+len(sig.span):]) is not None)
                other=next(a for a in g._contexts if a.ctx!=ctx)
                stats['ambiguous_context_accept']+=int(g.route(t[:i]+other.span+t[i:]) is not None)
        other=next(x for x in held if x['source']!=s and x['context']==ctx)
        stats['ambiguous_source_accept']+=int(g.route(t+tuple(other['ids'])) is not None)
    for r in m['cal']:stats['unknown_accept']+=int(g.route(r['ids']) is not None)
    s=m['groups']['held'][0];r=next(r for r in held if r['source']==s and r['context']=='E');d=next(r for r in held if r['source']==s and r['context']=='D')
    body.write(report('obs-E-'+s,'red',s,truth[s,'E'],revision=1,place=PLACES['E']),expected_prior=0)
    try:g.route(r['ids'])
    except ValueError:stale=True
    else:stale=False
    mem=mem.refresh();rev=g.refresh(mem)
    siblings=g.route(d['ids']);assert siblings is not None and siblings[0]==key(s,'D')
    assert g.route(r['ids']) is None
    body.write(report('obs-A-'+s,'red',s,truth[s,'A'],revision=1,place=PLACES['A']),expected_prior=0)
    mem=mem.refresh();revA=g.refresh(mem);assert g.route(d['ids']) is None
    gates=dict(known=stats['correct']==80 and stats['wrong']==stats['refused']==0,unknown=stats['unknown_accept']==0,
      ambiguity=all(stats[k]==0 for k in ('missing_context_accept','ambiguous_context_accept','ambiguous_source_accept')),
      revision=stale and rev=={'removed_sources':0,'removed_targets':1} and revA['removed_sources']>0)
    return dict(seed=seed,contexts=len(g._contexts),stats=stats,target_revision=rev,source_revision=revA,gates=gates,qualified=all(gates.values()),new_physical_ticks=0)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[evaluate(json.loads(f.read_text())) for f in a.paths];print(res);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
