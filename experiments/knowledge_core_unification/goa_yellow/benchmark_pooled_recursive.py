"""Pooled actual independent right-recursive intents. Certificate completions only."""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict, Counter
from hashlib import sha256
from pathlib import Path
import json, random
try:
    from .benchmark_right_continuation import world_case,run_case,CB,FULL,S
    from .right_recursive_continuation import issue_right_continuation
    from .benchmark_recursive_portfolio import sem
    from .benchmark_recursive_reasoning import oracle
    from .law_catalog import caller_catalog_pin
    from .benchmark_proofs_hkb import load_core,OWNER
    from .hkb_direct import bind_hkb_read
except ImportError:
    from benchmark_right_continuation import world_case,run_case,CB,FULL,S
    from right_recursive_continuation import issue_right_continuation
    from recursive_snapshot.benchmark_recursive_portfolio import sem
    from recursive_snapshot.benchmark_recursive_reasoning import oracle
    from recursive_snapshot.law_catalog import caller_catalog_pin
    from recursive_snapshot.benchmark_proofs_hkb import load_core,OWNER
    from recursive_snapshot.hkb_direct import bind_hkb_read

PARTS={k:tuple(range(s,s+6)) for k,s in [('fit',305101),('cal',305401),('gate',305701),('held',306001)]}
CAPS=(8192,32768,131072)
FAMS=('chain','cycle','branch','guarded','narrow_right','empty_seed')
STATIC=('portfolio_serial','portfolio_shortest','portfolio_equal','portfolio_shortest_equal','serial','fair','shortest','ready_shortest')
LEARNED=('learned','learned_conservative')

@dataclass
class Intent:
    c:tuple
    family:str
    size:int
    phase:int
    session:object=None
    token:object=None
    step:object=None
    spent:int=0
    done:bool=False
    closed:bool=False
    cert:object=None
    attempts:int=0
    last_read:int=0
    next_offer:int=0
    descriptor:tuple|None=None
    @property
    def key(self):
        # Declared full catalog law count and lengths only, never HKB rows,
        # fixture size/family, source identity or true answer.
        if self.descriptor is None:
            laws=self.c[2];self.descriptor=(len(laws),sum(len(x.path) for x in laws),sum(bool(x.guard) for x in laws))
        return self.descriptor
    @property
    def progress(self):
        z=self.step
        if z is None:return (0,0,0,0)
        return (int(z.ready_for_final),min(5,self.spent.bit_length()//2),min(5,z.states.bit_length()//2),min(5,z.slots.bit_length()//2))

# inspect named fields at startup, see session source

def cases(binding,core,seed,episode,part):
    n=2+episode%3;phase=int(episode%2)
    out=[]
    for i in range(n):
        # Common grammar/root outward degree across small/deep families; held
        # reverses size-vs-order and introduces new guarded narrow topologies.
        family=FAMS[(seed+i+episode)%len(FAMS)]
        if part=='held' and (seed+i+episode)%7==0:family='guarded_narrow'
        size=(9,25,57)[(seed+i+episode)%3]
        if part=='held':size=(81,37,13)[(seed+i+episode)%3]
        if phase:size+=8 if part!='held' else 16
        seed_i=seed*100+episode*7+i
        w,q,laws,_,_,_=world_case(binding,core,seed_i,family,size)
        rng=random.Random(seed_i+1531)
        # Independent actual interior topology and source groups; never alter
        # x0 outgoing slot cardinality. Same root shape can hide a short dead
        # end or long cyclic branching tail.
        rows=[f for f in w.facts if not (f.scope==S and f.subject!='x0' and (f.role=='edge' or f.role.startswith('eK')) and rng.random()<.05)]
        for j in range(rng.randrange(max(1,size//2))):
            a=f'x{rng.randrange(1,size)}';b=f'x{rng.randrange(size)}'
            da=w.entities[a];db=w.entities[b];role='edge' if da=='T' else f'e{da}_{db}'
            if role in w.schema:rows.append(core.Fact(f'fresh_{seed_i}_{j}',S,a,role,b,f'fresh_source_{seed_i}_{j%3}'))
        w=core.Map(dict(w.entities),w.roles,tuple(rows));expected=oracle(w,q,tuple(l for l in laws if not l.head.startswith('bg')))
        pin,pc=caller_catalog_pin(binding,w,laws,owner=OWNER,context=S,budget=CB);c=(w,q,laws,pin,pc,expected)
        out.append(Intent(c,family,size,phase))
    assert len({id(x.c[0]) for x in out})==n
    return out

def fresh(xs):return [Intent(x.c,x.family,x.size,x.phase) for x in xs]

def train(binding,base):
    tab=defaultdict(list);counts=Counter();data_work=0;fit_work=0
    for owner,x in base:
        cap=524288;w,q,laws,pin,pc,expected=x.c;token=object()
        issue=issue_right_continuation(binding,w,pin,q,laws,token=token,total_work_units=cap-pc,admission_budget=cap//2,verification_reserve=cap//4,budget=FULL,catalog_budget=CB)
        used=pc+issue.work;x.spent=used;data_work+=pc+issue.work+3+len(laws)*4
        if not issue.session:continue
        labels=[(x.key,x.progress,x.spent)]
        s=issue.session
        while used<cap:
            z=s.advance(w,token=token,budget=min(1024,cap-used));used+=z.stage_work;data_work+=z.stage_work;x.spent=used;x.step=z
            labels.append((x.key,x.progress,used))
            if z.ready_for_final:break
            if z.status=='refused':break
            if z.stage_work<=8:
                z=s.advance(w,token=token,budget=cap-used);used+=z.stage_work;data_work+=z.stage_work;x.spent=used;x.step=z
                labels.append((x.key,x.progress,used));break
        if not z.ready_for_final:continue
        z=s.advance_final(w,token=token,budget=cap-used);used+=z.stage_work;data_work+=z.stage_work
        if not z.complete:continue
        assert sem(z.result,'right_regular')==expected
        counts['verified']+=1
        for k,p,u in labels:
            # Actual future completion cost from FIT only, including final
            # verifier; no count/partial reward or answer retained.
            for kk in ((k,p),(k,p[:2])):
                tab[kk].append((owner,max(1,used-u)));fit_work+=2
            if p==(0,0,0,0):
                for kk in ((k,()),((),())):
                    tab[kk].append((owner,used));fit_work+=2
            counts['labels']+=1
    frozen={k:tuple(sorted(v for _,v in a)) for k,a in tab.items() if len({o for o,_ in a})>=3 and len(a)>=6}
    return frozen,dict(counts)|{'data_work':data_work,'fit_work':fit_work,'bins':len(frozen)}

def estimate(x,tab,learn=False,conservative=False):
    keys=((x.key,x.progress),(x.key,x.progress[:2]),(x.key,()),((),())) if learn else ((x.key,()),((),()))
    for k in keys:
        a=tab.get(k)
        if a:
            z=a[(len(a)-1)* (3 if conservative else 1)//(4 if conservative else 2)]
            return max(1,z if learn and k[1] else z-x.spent)
    return 1<<30

def run(binding,original,cap,policy,tab):
    xs=fresh(original);remaining=cap;fee=read=verify=pin_work=0;history=[];turn=0
    quantum=max(512,cap//(2*len(xs)));reserve=cap//(4*len(xs))
    # Declared key computation requires traversing laws once per intent.
    # Charge each selection conservatively by features+comparison work, even
    # static variants. No free oracle job sizes or current frontier counts.
    while remaining>0 and any(not x.closed for x in xs):
        active=[i for i,x in enumerate(xs) if not x.closed]
        learned=policy.startswith('learned');short=policy in ('shortest','portfolio_shortest','portfolio_shortest_equal','ready_shortest') or learned
        dispatch=2+len(xs)+(sum(3+len(xs[i].c[2])*4 for i in active if xs[i].descriptor is None)+len(active)*(18 if learned else 5) if short else len(active))
        if dispatch>=remaining:break
        remaining-=dispatch;fee+=dispatch
        if policy=='fair':idx=next(i for k in range(len(xs)) if (i:=(turn+k)%len(xs)) in active);turn=(idx+1)%len(xs)
        elif short:
            idx=min(active,key=lambda i:(0 if policy=='ready_shortest' and xs[i].step is not None and xs[i].step.ready_for_final else 1,estimate(xs[i],tab,learned,policy.endswith('conservative')),i))
        else:idx=active[0]
        x=xs[idx];w,q,laws,pin,pc,expected=x.c
        if policy.startswith('portfolio'):
            if remaining<pc:x.closed=True;continue
            offer=remaining//len(active) if policy.endswith('equal') else remaining
            if offer<pc:x.closed=True;continue
            r=run_case(binding,x.c,offer,'portfolio');assert r['work']<=offer
            remaining-=r['work'];x.spent+=r['work'];read+=r['read'];verify+=r['verify'];pin_work+=pc;x.done=bool(r['exact']);x.closed=True
        else:
            if x.session is None:
                if pc+reserve+8>remaining:x.closed=True;continue
                # Pin is constructed from actual current HKB and charged per
                # intent; use one issuance, no cross-intent state or authority.
                remaining-=pc;pin_work+=pc;x.spent+=pc;x.token=object()
                r=issue_right_continuation(binding,w,pin,q,laws,token=x.token,total_work_units=cap-pc,
                    admission_budget=min(remaining,cap-reserve-pc),verification_reserve=reserve,budget=FULL,catalog_budget=CB)
                remaining-=r.work;x.spent+=r.work;read+=r.read_work
                if r.session is None:x.closed=True;continue
                x.session=r.session;x.last_read=r.read_work
            if remaining<8:break
            ready=x.step is not None and x.step.ready_for_final
            # Once producer ready, independent final verification gets all
            # currently available pooled resource; cost debited, no guessed
            # proof/partial value. A nonready stage retains private frontier.
            offer=remaining if ready else min(max(quantum,x.next_offer),remaining)
            if policy=='serial' and not ready:offer=remaining
            before=x.spent;z=(x.session.advance_final if ready else x.session.advance)(w,token=x.token,budget=offer)
            assert 0<=z.stage_work<=offer
            remaining-=z.stage_work;x.spent+=z.stage_work
            old=x.step;x.step=z;x.attempts+=1
            # read/verify separate stage deltas, issue read already counted
            read+=z.read_work-x.last_read;x.last_read=z.read_work
            verify+=z.verification_work-(old.verification_work if old else 0)
            if z.complete:
                assert sem(z.result,'right_regular')==expected;x.done=True;x.closed=True;x.cert=z.result.certificate
            else:
                assert z.result is None
                if z.status=='refused' or z.reason=='final_reserve_protected' or ready:x.closed=True
                elif z.stage_work<=8 and not z.ready_for_final:
                    if offer>=remaining+z.stage_work:x.closed=True
                    else:x.next_offer=max(quantum,offer*2)
                else:x.next_offer=0
            assert x.spent>=before
        history.append(idx)
        if len(history)>256:raise AssertionError('unbounded scheduling')
    assert 0<=remaining<=cap
    return {'exact':sum(x.done for x in xs),'intents':len(xs),'work':cap-remaining,'fee':fee,'pin':pin_work,'read':read,'verify':verify,'per_intent':[int(x.done) for x in xs],'steps':len(history),'unsafe':0}

def summarize(rows,policies):
    return {p:{k:sum(r[4][p][k] for r in rows) for k in ('exact','intents','work','fee','pin','read','verify','steps','unsafe')} for p in policies}

def panel(binding,core,part,tab):
    rows=[];policies=STATIC+LEARNED
    for owner in PARTS[part]:
        for episode in range(6):
            base=cases(binding,core,owner,episode,part)
            versions=[x.c[0].version for x in base]
            for cap in CAPS:
                arms={p:run(binding,base,cap,p,tab) for p in policies}
                assert versions==[x.c[0].version for x in base]
                rows.append((owner,episode,cap,len(base),arms,tuple(x.family for x in base),tuple(x.size for x in base)))
    return rows

def all_run(core):
    binding=bind_hkb_read(core.read);fit=[]
    for owner in PARTS['fit']:
        for ep in range(6):fit.extend((owner,x) for x in cases(binding,core,owner,ep,'fit'))
    tab,train_stats=train(binding,fit)
    output={'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'continuation_sha256':sha256(Path(__file__).with_name('right_recursive_continuation.py').read_bytes()).hexdigest(),'training':train_stats,'caps':CAPS,'parts':PARTS,'scope':'actual pinned HKB independent right-read certificates; detached pooled budget; partial progress is not reward'}
    rows={part:panel(binding,core,part,tab) for part in ('cal','gate','held')}
    cal=summarize(rows['cal'],STATIC+LEARNED);champion=max(STATIC,key=lambda p:(cal[p]['exact'],-cal[p]['work']));learner=max(LEARNED,key=lambda p:(cal[p]['exact'],-cal[p]['work']))
    output.update({'cal_champion':champion,'cal_learner':learner})
    for part,rr in rows.items():
        groups={}
        for owner,ep,cap,n,a,families,sizes in rr:
            for k in ('owner:'+str(owner),'cap:'+str(cap),'n:'+str(n),'phase:'+str(ep%2)):
                g=groups.setdefault(k,[0,0]);g[0]+=a[champion]['exact'];g[1]+=a[learner]['exact']
            for i,f in enumerate(families):
                for k in ('family:'+f,'depth:'+str(sizes[i])):
                    g=groups.setdefault(k,[0,0]);g[0]+=a[champion]['per_intent'][i];g[1]+=a[learner]['per_intent'][i]
        output[part]={'summary':summarize(rr,STATIC+LEARNED),'episodes':len(rr),'distinct_current_maps':len({(r[0],r[1],i) for r in rr for i in range(r[3])}),'coverage_groups':groups,'regressions':{k:v for k,v in groups.items() if v[1]<v[0]}}
    g=output['gate']['summary'];output['enabled']=bool(not output['gate']['regressions'] and g[learner]['exact']>=g[champion]['exact']+2 and g[learner]['work']<=g[champion]['work']);return output

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output');a=p.parse_args();r=all_run(load_core(a.hkb_core));s=json.dumps(r,indent=2,sort_keys=True)
    if a.output:Path(a.output).write_text(s+'\n')
    print(s)
