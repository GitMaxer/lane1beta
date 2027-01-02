"""Fresh prospective dense multi-hop right-linear transition repair."""
import argparse,json,random
from pathlib import Path
from statistics import median
from itertools import product
from collections import Counter
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S,oracle
from .benchmark_revision_repair import sem
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .regular_recursive import certified_regular_read
from .recursive_transition_repair import repair_right_transitions
def seq(c,n,density,seed):
    rng=random.Random(seed);names=[f'x{i}' for i in range(n)]
    roles=tuple(c.Role(p,'T','T',False) for p in ('x','y','z','h','m','t'))
    rows=[];i=0
    def fact(p,a,b,s):
        nonlocal i
        i+=1;return c.Fact(f'f{i}',S,a,p,b,s)
    for p in ('x','y','z'):
        for a,b in product(names,names):
            if rng.random()<density:rows.append(fact(p,a,b,f'g{rng.randrange(8)}'))
    bases=(fact('t',names[-1],names[0],'base1'),fact('t',names[-2],names[0],'base2'))
    rows.extend(bases);w=c.Map({a:'T' for a in names},roles,tuple(rows))
    laws=(c.Law('h-to-m',('x','y','z','m'),'h'),c.Law('m-to-h',('x','y','z','h'),'m'),c.Law('terminal-h',('t',),'h'),c.Law('terminal-m',('t',),'m'))
    from .proofs import Query
    q=Query(names[0],'h');steps=[('initial',w)]
    new=fact('x',names[0],names[-1],'new')
    steps.append(('insert',w:=w.revise(add=(new,))))
    steps.append(('delete',w:=w.revise(retract=(new.key,))))
    steps.append(('alternate_base',w:=w.revise(retract=(bases[0].key,))))
    steps.append(('last_base',w:=w.revise(retract=(bases[1].key,))))
    restored=fact('t',names[-1],names[-1],'restored')
    steps.append(('new_base',w:=w.revise(add=(restored,))))
    f=next(r for r in rows if r.role=='y')
    cor=fact(f.role,f.subject,f.obj,'source-only')
    steps.append(('source_only',w:=w.revise(add=(cor,))))
    steps.append(('source_retract',w:=w.revise(retract=(cor.key,))))
    return q,laws,steps
def run(c):
    b=bind_hkb_read(c.read);rows=[];wins={str(x):Counter() for x in (16384,65536,262144,524288)};errors=[]
    for i,(n,d) in enumerate(product((10,20,36,44),(.12,.32,.58))):
        q,laws,steps=seq(c,n,d,673011+i*577);old={"all":None,"selective":None,"ratio":None}
        for j,(event,w) in enumerate(steps):
            pin,fee=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);expected=oracle(w,q,laws)
            row=dict(n=n,density=d,step=j,event=event,expected=expected[0],values=len(expected[1]))
            def call(mode,cap):
                if fee>cap:return None,cap
                kw=dict(total_work_units=cap-fee,budget=FULL)
                if mode=='cold':r=certified_regular_read(b,w,pin,q,laws,**kw)
                else:r=repair_right_transitions(b,w,pin,q,laws,previous=old[mode],selective=mode!='all',retention_ratio=8 if mode=='ratio' else 0,**kw)
                assert r.work+fee<=cap
                if r.complete and sem(r.result)!=expected:errors.append((n,d,event,mode,cap,'oracle'))
                if not r.complete and r.result is not None:errors.append((n,d,event,mode,cap,'partial'))
                return r,r.work+fee
            for m in ('cold','all','selective','ratio'):
                rr,used=call(m,FULL.max_work_units)
                row[m]=dict(work=used,complete=rr.complete)
                if m!='cold':row[m].update(reused=rr.reused,rebuilt=rr.rebuilt,stored_entries=rr.stored_entries)
                for cap in map(int,wins):
                    if j:
                        rr2,_=call(m,cap);wins[str(cap)][m]+=int(rr2 and rr2.complete)
                if m!='cold':old[m]=rr.handle if rr.complete else None
            rows.append(row)
    warm=[r for r in rows if r['step'] and r['cold']['complete'] and r['selective']['complete']]
    summary=dict(all_snapshots=len(rows),warm_paired=len(warm),warm_selective_wins=sum(r['selective']['work']<r['cold']['work'] for r in warm),warm_ratio=median(r['selective']['work']/r['cold']['work'] for r in warm),work={m:sum(r[m]['work'] for r in rows) for m in ('cold','all','selective','ratio')},complete={m:sum(r[m]['complete'] for r in rows) for m in ('cold','all','selective','ratio')})
    return dict(rows=rows,summary=summary,equal_caps=wins,errors=errors)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(d,indent=2));print(json.dumps({k:v for k,v in d.items() if k!='rows'},indent=2));assert not d['errors']
