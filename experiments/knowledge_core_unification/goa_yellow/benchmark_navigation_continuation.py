"""Fresh actual HKB continuation versus exact one-shot and full reread controls."""
from __future__ import annotations
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
try:
    from .navigation_continuation import NavigationContinuation
    from .navigation_continuation_fixture import fixture,oracle,score,operate,terminal,choose,load_actual,NOVEL
    from .hkb_direct import bind_hkb_read
except ImportError:
    from navigation_continuation import NavigationContinuation
    from navigation_continuation_fixture import fixture,oracle,score,operate,terminal,choose,load_actual,NOVEL
    from nav_snapshot.hkb_direct import bind_hkb_read

# Fresh independent owner groups. Explicit second panel dense rotated inputs.
SEEDS=tuple(range(176101,176113))
CAPS=(512,1024,2048,4096,8192)
POLICIES=('exact','reuse_once','repeat_two','reuse_two','repeat_three','reuse_three')

def repeated(c,cap,three):
    stages=(('local',512),('refine',1024),('deep',cap)) if three else (('local',512),('deep',cap))
    work=0;p=None;calls=0
    for mode,limit in stages:
        if work>=cap or (p is not None and terminal(p)):break
        r=operate(c,mode,min(limit,cap-work));work+=r.work_units;calls+=1
        p=r if p is None else choose(p,r)
    return p,work,calls

def reuse(binding,c,cap,stages):
    token=object();session=NavigationContinuation(binding,c.world,c.intent,c.nav,token=token,total_budget=cap)
    p=None;calls=0;last=None;cost=Counter();new=reused=0
    for limit,seed_limit,budget in stages:
        remaining=cap-(last.total_work if last else 0)
        if remaining<=0 or (p is not None and terminal(p)):break
        last=session.advance(c.world,c.intent,c.nav,token=token,budget=min(budget,remaining),
                             candidate_limit=limit,seed_limit=seed_limit)
        calls+=1;cost.update(vars(last.cost));new+=last.new_slots;reused+=last.reused_slots
        p=last.read if p is None else choose(p,last.read)
    return p,last.total_work,calls,dict(cost),new,reused,last

def signature(r):
    return (r.status,r.selected_batch_complete,r.invariant_values,
        tuple((a.subject,a.zone,a.score,a.status,a.reason,a.values,tuple(e.id for e in a.observations),a.selected_source_ids) for a in r.alternatives))

def run(core):
    binding=bind_hkb_read(core.read);rows=[];high_parity=Counter()
    for seed in SEEDS:
        for family in NOVEL:
            # fixture's rotation selector is extended by explicit parameter
            # below via benchmark helper, without changing its prior panel.
            c=fixture(core,seed,family,rotate=True);o=oracle(c);version=c.world.version
            for cap in CAPS:
                exact=operate(c,'deep',cap)
                arm={'exact': (exact,exact.work_units,1,{},0,0,None)}
                for s in ('two','three'):
                    p,work,calls=repeated(c,cap,s=='three');arm['repeat_'+s]=(p,work,calls,{},0,0,None)
                arm['reuse_once']=reuse(binding,c,cap,((256,16,cap),))
                arm['reuse_two']=reuse(binding,c,cap,((8,4,512),(256,16,cap)))
                arm['reuse_three']=reuse(binding,c,cap,((8,4,512),(24,8,1024),(256,16,cap)))
                out={}
                for method,(r,work,calls,cost,new,reused,last) in arm.items():
                    assert work<=cap and c.world.version==version
                    st=score(c,o,r)
                    st.update(work=work,calls=calls,cost=cost,new_slots=new,reused_slots=reused,
                              scores=(last.total_scores if last else 0),scanned=(last.scanned if last else 0))
                    if last is not None:
                        # Unique score count no more than distinct scanned active
                        # candidates (pending scored record can add one).
                        assert last.total_scores<=last.scanned+1
                    out[method]=st
                    if cap==CAPS[-1] and method.startswith('reuse'):
                        high_parity[method+'_all']+=1
                        high_parity[method+'_same_signature']+=signature(r)==signature(exact)
                        high_parity[method+'_same_complete']+=bool(st['exact'])==bool(score(c,o,exact)['exact'])
                rows.append((family,cap,seed,out))
    def stats(rr):
        return {m:{k:sum(z[3][m][k] for z in rr) for k in ('exact','partial','closed','unsafe','work','calls','new_slots','reused_slots','scores','scanned')}
            |{'queries':len(rr),'cost':dict(sum_counters(z[3][m]['cost'] for z in rr)),'statuses':dict(Counter(z[3][m]['status'] for z in rr))}
            for m in POLICIES}
    return {'seeds':SEEDS,'caps':CAPS,'summary':stats(rows),'by_cap':{str(c):stats([z for z in rows if z[1]==c]) for c in CAPS},
            'high_cap_parity':dict(high_parity),'source_pins':{p.name:sha256(p.read_bytes()).hexdigest() for p in (Path(__file__).with_name('nav_snapshot') if Path(__file__).with_name('nav_snapshot').exists() else Path(__file__).parent).glob('*.py') if p.name in ('navigation_read.py','extraction.py','hkb_direct.py')},
            'continuation_sha256':sha256(Path(__file__).with_name('navigation_continuation.py').read_bytes()).hexdigest(),'fixture_sha256':sha256(Path(__file__).with_name('navigation_continuation_fixture.py').read_bytes()).hexdigest(),
            'scope':'same immutable pinned Map and owner 64D candidate batch; independent per-slot and final combined-view verification; no geometry/identity/native authority'}

def sum_counters(items):
    c=Counter()
    for x in items:c.update(x)
    return c

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output');a=p.parse_args()
    r=run(load_actual(a.hkb_core));s=json.dumps(r,indent=2,sort_keys=True)
    if a.output:Path(a.output).write_text(s+'\n')
    print(s)
