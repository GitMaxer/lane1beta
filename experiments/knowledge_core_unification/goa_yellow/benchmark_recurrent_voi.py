"""Actual right-regular external missing-slot acquisition planning, detached."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
from collections import Counter,defaultdict
from dataclasses import replace
from fractions import Fraction as F
from time import perf_counter_ns
from experiments.knowledge_core_unification.goa_yellow.benchmark_proofs_hkb import load_core,OWNER
from experiments.knowledge_core_unification.goa_yellow.benchmark_recursive_reasoning import FULL,S,oracle as bottom_up
from experiments.knowledge_core_unification.goa_yellow.benchmark_regular_why_not_oracle import raw_oracle,actual_causes,actual_inactive
from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
from experiments.knowledge_core_unification.goa_yellow.law_catalog import caller_catalog_pin,CatalogBudget
from experiments.knowledge_core_unification.goa_yellow.proofs import Query
from experiments.knowledge_core_unification.goa_yellow.regular_why_not import explain_right_why_not
from experiments.knowledge_core_unification.goa_yellow.regular_empty_census import read_right_empty_census
from benchmark_u16_tight_reach_voi import upper_cp,lower_cp
SPLITS={'fit':841101,'cal':842101,'gate':843101,'held':844101}
FAMILIES=('bridge','chain','guard','decoy')
CAP=32768;FEATURE_CAP=256;ACTION_FEE=17
STATIC=('cheap_terminal','cheap_unlock','cheap_uniform','rich_reach','rich_completion','rich_unlock')
CB=CatalogBudget();GOALS=('v0','v1','v2')

def fixture(h,seed,family,shift):
    rng=random.Random(seed);nodes=['r','A','B','C','D','E']+[f'x{i}' for i in range(10 if shift else 4)]
    entities={n:'N' for n in nodes}|{f'v{i}':'V' for i in range(6)}|{'yes':'Flag','no':'Flag'}
    roles=tuple(h.Role(p,'N','N',False) for p in ('e','f','j'))+(h.Role('h','N','V',False),h.Role('k','N','V',False),h.Role('t','N','V',False),h.Role('g','N','Flag',True))
    laws=tuple(l for head,tail in (('h','k'),('k','h')) for l in (h.Law('step_'+head,('e',tail),head),h.Law('long_'+head,('j','e',tail),head),h.Law('gated_'+head,('f',tail),head,guard=('g','yes')),h.Law('terminal_'+head,('t',),head)))
    rows=[];hidden=[]
    def add(a,p,v,hide=False):
        k=f'row{len(rows)}';f=h.Fact(k,S,a,p,v,f'src{len(rows)%11}');rows.append(f)
        if hide:hidden.append(k)
    # Caller goal names belong to known public vocabulary, fixed before
    # actual hidden rows produced. Task family controls topology only.
    labels=list(GOALS);rng.shuffle(labels)
    rich=labels[:rng.choice((2,3))];distr=[f'v{i}' for i in (3,4,5)]
    # Initial root terminal observation is withheld, not an invented answer.
    add('r','t',rng.choice(list(GOALS)+distr*(2 if shift else 1)),True)
    # Nested extensional prefix includes potential distractor.
    add('r','j','D',True);add('D','e','E');add('E','e','D');add('E','t',rng.choice(distr))
    if family=='bridge':
        add('r','e','A',True);add('A','e','B');add('B','e','A')
        for i,v in enumerate(rich):add(('A','B')[i%2],'t',v)
        add('r','g','no')
    elif family=='chain':
        add('r','e','A',True);add('A','e','B',True);add('B','e','A')
        for v in rich:add('B','t',v)
        add('r','g','no')
    elif family=='guard':
        add('r','g','yes' if rng.random()<(.4 if shift else .70) else 'no',True);add('r','f','A')
        add('A','e','B');add('B','e','A')
        for i,v in enumerate(rich):add(('A','B')[i%2],'t',v)
        # Another offered extensional action may lead to one distractor/value.
        add('r','e','C',True);add('C','t',rng.choice(list(GOALS)+distr*2))
    else:
        add('r','e','A',True);add('A','e','B');add('B','e','A')
        add('A','t',rng.choice(distr));add('r','g','yes' if rng.random()<.5 else 'no',True)
        add('r','f','C');add('C','t',rng.choice(list(GOALS)+distr))
        if rng.random()<.5:add('D','t',rng.choice(GOALS))
    # Shifted larger background / reachable branches; no extra row in a hidden
    # slot. Existing typed roles use nonfunctional positive set semantics.
    bg=[n for n in nodes if n.startswith('x')]
    for i,x in enumerate(bg):
        add(x,'e',bg[(i+1)%len(bg)])
        if rng.random()<.5:add(x,'t',rng.choice(list(GOALS)+distr))
    if shift and rng.random()<.5:
        # Attach reachable background along an otherwise observed nonhidden node.
        add('B','j',bg[0]);add(bg[0],'g','yes')
    provider=h.Map(entities,roles,tuple(rows));current=provider.revise(retract=tuple(hidden))
    assert all(len(provider.lookup(S,f.subject,f.role))==1 and not current.lookup(S,f.subject,f.role) for f in rows if f.key in hidden)
    return current,provider,Query('r','h'),laws,frozenset(hidden)

def read_mode(b,w,q,laws,kind):
    cap=CAP
    try:p,pc=caller_catalog_pin(b,w,laws,owner=OWNER,context=S,budget=replace(CB,max_work_units=cap))
    except ValueError:return dict(complete=False,work=cap,reason='pin_deferred',keys=(),causes={},quality=0)
    used=pc;target=GOALS[0]
    op=read_right_empty_census if kind=='cheap' else explain_right_why_not
    for _ in range(2):
        r=op(b,w,p,q,laws,total_work_units=cap-used,target=target,budget=FULL);used+=r.work
        assert used<=cap and not r.execution_permitted and not r.write_permitted and not r.hkb_support_qualified
        if not r.complete:
            assert r.closure is None and not r.questions
            return dict(complete=False,work=used,reason=r.reason,keys=(),causes={},quality=0)
        values={v.object:v.status for v in r.closure.values}
        expected=bottom_up(w,q,laws);assert (r.closure.status,values)==expected,(kind,expected,r.closure.status,values)
        goals=set(GOALS)&set(values);quality=len(goals);missing=[g for g in GOALS if g not in goals]
        if target in goals and missing:
            target=missing[0];continue
        need=bool(missing)
        cs,ina,vs,states=raw_oracle(w,q,laws,S)
        assert set(values)==vs
        keys=tuple(sorted((x.subject,x.predicate,x.target_type) for x in r.questions))
        assert {(s,p) for s,p,t in keys}==({(x[0],x[1]) for x in cs} if need else set())
        assert all(x.object is None and not x.execution_permitted and not x.write_permitted and x.generation==w.version and x.scope_version==w.scope_versions[S] and w.lookup(S,x.subject,x.predicate)==() for x in r.questions)
        causes={}
        if kind=='rich':
            assert actual_causes(r)==(cs if need else set()) and actual_inactive(r)==(ina if need else {})
            by={x.key:x for x in r.closure.productions};depth={x.state:x.depth for x in r.closure.tree}
            for x in r.questions:
                c=x.causes;states0={a.state for a in c};terminal=sum(a.kind=='accepting_seed' or (a.kind=='extensional_prefix' and by[a.law].tail is None and a.position==len(by[a.law].prefix)-1) for a in c)
                recursive=sum(a.kind=='extensional_prefix' and by[a.law].tail is not None for a in c)
                causes[x.subject,x.predicate]=dict(causes=len(c),state_count=len(states0),min_depth=min(depth[a.state] for a in c),terminal_cause=terminal,recursive_cause=recursive,guard_cause=sum(a.kind=='missing_guard' for a in c))
        return dict(complete=True,work=used,reason=r.reason,keys=keys,causes=causes,quality=quality,values=values)
    raise AssertionError('target selection repeated absent goal')

def state(b,w,provider,q,laws,removed,depth,stats):
    modes={m:read_mode(b,w,q,laws,m) for m in ('cheap','rich')}
    stats['query_modes']+=2;stats['work']+=sum(z['work'] for z in modes.values())
    valid=[z for z in modes.values() if z['complete']]
    if not valid:
        return dict(modes={m:{k:v for k,v in z.items() if k not in ('keys','causes','values')} for m,z in modes.items()},quality=0,actions=[],availability_work=0,cheap_fee=0,rich_fee=0)
    z=valid[0]
    if len(valid)==2:
        assert modes['cheap']['keys']==modes['rich']['keys'] and modes['cheap']['values']==modes['rich']['values']
    quality=z['quality'];keys=z['keys'];offers=[];avail=1
    # External fixture availability advertisement only: actual original
    # withheld slot, no row value/source passed to agenda. Natural absence
    # not availability. Check current empty and one exact removed row.
    for a,p,t in keys:
        avail+=3;rows=provider.lookup(S,a,p)
        if len(rows)!=1 or rows[0].key not in removed:continue
        r=rows[0];avail+=5
        assert w.lookup(S,a,p)==() and r.key not in w.records and w.entities[r.obj]==t and p in ('e','f','j','t','g')
        offers.append((a,p,t))
    assert len(offers)<=5
    cheap_fee=1+2*len(offers);rich_fee=cheap_fee;actions=[]
    for a,p,t in offers:
        f=dict(role='terminal' if p=='t' else 'guard' if p=='g' else 'bridge',prefix_role=p,quality=quality,menu=len(offers))
        if modes['rich']['complete']:
            v=modes['rich']['causes'][a,p];rich_fee+=3+v['causes'];f.update(v)
        actions.append(dict(features=f))
    assert avail+cheap_fee<=FEATURE_CAP and avail+rich_fee<=FEATURE_CAP
    stats['work']+=avail+cheap_fee+rich_fee
    n=dict(modes={m:{k:v for k,v in z.items() if k not in ('keys','causes','values')} for m,z in modes.items()},quality=quality,actions=actions,availability_work=avail,cheap_fee=cheap_fee,rich_fee=rich_fee)
    if not depth:return n
    for key,a in zip(offers,actions):
        u,p,t=key;assert w.lookup(S,u,p)==()
        row,=provider.lookup(S,u,p);assert row.key in removed
        bef=w.version;tm=perf_counter_ns();nw=w.revise(add=(row,));wall=perf_counter_ns()-tm
        assert w.version==bef and nw.version!=bef and nw.lookup(S,u,p)==(row,)
        # External fixture exact one-add integrity, not a GOA global scan.
        assert len(nw.records)==len(w.records)+1 and all(nw.records[k]==v for k,v in w.records.items()) and w.schema==nw.schema
        stats['census_rows']+=len(w.records)+1;stats['revision_wall_ns']+=wall;stats['reveals']+=1;stats['work']+=ACTION_FEE
        nxt=state(b,nw,provider,q,laws,removed,depth-1,stats)
        # Partial/deferred successors never credited; valid independent actual proof only.
        if any(z['complete'] for z in nxt['modes'].values()):assert nxt['quality']>=quality
        a.update(external=ACTION_FEE,child=nxt)
    return n

def feature_mode(policy):
    return 'rich' if policy.startswith('rich') or policy in ('oracle_paid','learn') else 'cheap'
def node_cost(n,mode,planning,name):
    q=n['modes'][mode]
    if not q['complete']:return q['work']
    if not planning:return q['work']
    fee=0 if name=='oracle_free' else n['rich_fee'] if mode=='rich' else n['cheap_fee']
    if name=='learn':fee+=4+2*len(n['actions'])
    assert n['availability_work']+fee<=FEATURE_CAP
    return q['work']+n['availability_work']+fee

def choose(n,name,seed,stage):
    a=n['actions']
    if not a:return None
    if name=='cheap_uniform':return random.Random(seed+stage*193).randrange(len(a))
    def key(i):
        f=a[i]['features'];role=f['role']
        if name=='cheap_terminal':return role!='terminal',role=='guard',i
        if name=='cheap_unlock':return role=='terminal',role=='guard',i
        if name=='rich_reach':return -f['state_count'],-f['causes'],f['min_depth'],i
        if name=='rich_completion':return -f['terminal_cause'],f['min_depth'],-f['state_count'],i
        if name=='rich_unlock':return -f['recursive_cause'],-f['guard_cause'],-f['state_count'],i
        if name in ('greedy','greedy_stop'):
            ch=a[i]['child'];return -ch['quality'],ch['modes']['cheap']['work'],i
        raise ValueError(name)
    i=min(range(len(a)),key=key)
    if name=='greedy_stop' and a[i]['child']['quality']<=n['quality']:return None
    return i

def play(node,name,k,seed,*,override=None,continuation=None):
    def run(n,left,stage):
        if not left:
            z=n['modes']['cheap'] if n['modes']['cheap']['complete'] else n['modes']['rich']
            return (n['quality'] if z['complete'] else 0,z['work'],())
        if stage and continuation is not None:nm=continuation
        else:nm=name
        mode=feature_mode(nm);z=n['modes'][mode]
        if not z['complete']:return 0,z['work'],()
        q=n['quality'];base=node_cost(n,mode,True,nm)
        if q==len(GOALS) or not n['actions']:return q,base,()
        if nm.startswith('oracle'):
            options=[(q,base,())]
            for i,a in enumerate(n['actions']):
                q2,c,s=run(a['child'],left-1,stage+1);options.append((q2,base+a['external']+c,(i,)+s))
            return min(options,key=lambda x:(-x[0],x[1],x[2]))
        i=override if stage==0 and override is not None else choose(n,nm,seed,stage)
        if i is None:return q,base,()
        a=n['actions'][i];q2,c,s=run(a['child'],left-1,stage+1)
        return q2,base+a['external']+c,(i,)+s
    q,w,s=run(node,k,0)
    assert w<=(k+1)*(CAP+FEATURE_CAP)+k*ACTION_FEE
    # Absolute current target count; baseline current proof is same objective.
    return dict(quality=q,gain=q-node['quality'],work=w,path=s,steps=len(s))

def build(h,b,part):
    rs=[];stats=Counter()
    for i in range(64):
        seed=SPLITS[part]+i*17;fam=random.Random(seed+7993).choice(FAMILIES)
        w,p,q,ls,removed=fixture(h,seed,fam,part=='held');before=w.version;tree=state(b,w,p,q,ls,removed,2,stats);assert w.version==before
        rs.append(dict(seed=seed,family=fam,tree=tree))
    return rs,dict(stats)
def scores(rs,m,k):return [(r['seed'],r['family'],play(r['tree'],m,k,r['seed'])) for r in rs]
def metric(rs):return dict(n=len(rs),quality=sum(z[2]['quality'] for z in rs),gain=sum(z[2]['gain'] for z in rs),work=sum(z[2]['work'] for z in rs),steps=sum(z[2]['steps'] for z in rs))
def diff(a,b):
    g=defaultdict(lambda:[0,0]);gain=loss=old=new=0
    for x,y in zip(a,b):
        assert x[:2]==y[:2];u,v=x[2],y[2];gain+=v['quality']-u['quality'];loss+=int(v['quality']<u['quality']);g[x[1]][0]+=u['quality'];g[x[1]][1]+=v['quality']
        if u['quality']==v['quality']:old+=u['work'];new+=v['work']
    return dict(gain=gain,loss_owners=loss,matched_old=old,matched_new=new,matched_work_increase=(new-old)/old if old else 0,group_loss={f:z for f,z in g.items() if z[1]<z[0]})
def rank(z):m=metric(z);return -m['quality'],m['work']

def bucket(f,k):
    return (k,f['role'],min(3,f.get('state_count',0)),min(2,f.get('min_depth',0)),int(f.get('terminal_cause',0)>0),int(f.get('recursive_cause',0)>0),f['quality'],min(3,f['menu']))
def fit_table(rows,champ,k):
    # Actual final certified quality under forced action + fixed continuation.
    groups=defaultdict(lambda:defaultdict(list))
    for r in rows:
        n=r['tree']
        if not n['modes']['rich']['complete']:continue
        for i,a in enumerate(n['actions']):
            if 'child' not in a:continue
            z=play(n,'oracle_paid' if False else 'rich_reach',k,r['seed'],override=i,continuation=champ)
            groups[bucket(a['features'],k)][r['seed']].append(max(0,z['gain']))
    eligible={key:v for key,v in groups.items() if len(v)>=8};tests=6*len(eligible);lev=F(1,20*max(1,tests));tab={}
    for key,g in eligible.items():
        n=len(g);lo=F(0);hi=F(0)
        for j in (1,2,3):
            all_yes=sum(all(x>=j for x in v) for v in g.values());any_yes=sum(any(x>=j for x in v) for v in g.values())
            lo+=lower_cp(n,all_yes,lev);hi+=upper_cp(n,any_yes,lev)
        tab[key]=dict(n=n,lower=float(lo),upper=float(hi))
    return tab,tests
def learner_scores(rows,champ,k,tab):
    out=[]
    for r in rows:
        n=r['tree'];base=choose(n,champ,r['seed'],0) if n['modes'][feature_mode(champ)]['complete'] else None
        switched=False
        if base is not None and n['modes']['rich']['complete']:
            bb=tab.get(bucket(n['actions'][base]['features'],k));opts=[]
            for i,a in enumerate(n['actions']):
                t=tab.get(bucket(a['features'],k))
                if bb and t and t['lower']>bb['upper']:opts.append((-(t['lower']-bb['upper']),i))
            if opts:base=min(opts)[1];switched=True
        # Actual learner pays rich state features/inference at first action;
        # if no rich qualification, abstain to unchanged champion cost.
        if n['modes']['rich']['complete'] and base is not None:
            # use exact paid participant with forced first action; no hidden selection.
            z=play(n,'rich_reach',k,r['seed'],override=base,continuation=champ)
            z['work']+=4+2*len(n['actions']);assert z['work']<=(k+1)*(CAP+FEATURE_CAP)+k*ACTION_FEE
        else:z=play(n,champ,k,r['seed'])
        z['switched']=switched;out.append((r['seed'],r['family'],z))
    return out
def gate(rs,champ,k,tab):
    z=learner_scores(rs,champ,k,tab);ds={m:diff(scores(rs,m,k),z) for m in STATIC}
    base=scores(rs,champ,k);sw=[i for i,v in enumerate(z) if v[2]['switched']]
    loss=sum(z[i][2]['quality']<base[i][2]['quality'] for i in sw);upper=float(upper_cp(len(sw),loss,F(1,320)))
    ok=all(d['gain']>=3 and not d['group_loss'] and d['matched_work_increase']<=.05 for d in ds.values()) and not loss and upper<=.20
    return ok,dict(metric=metric(z),switches=len(sw),losses=loss,loss_upper=upper,comparisons=ds)

def run(h):
    b=bind_hkb_read(h.read);fit,fs=build(h,b,'fit');cal,cs=build(h,b,'cal')
    champ={k:min(STATIC,key=lambda m:(rank(scores(fit,m,k)),m)) for k in (1,2)}
    # Predeclared exact joint two-step opportunity gate.
    opportunity=all(diff(scores(rs,champ[2],2),scores(rs,o,2))['gain']>=3 for rs in (fit,cal) for o in ('oracle_free','oracle_paid'))
    tab,tests=fit_table(fit,champ[2],2) if opportunity else ({},0)
    cal_pass,cal_diag=gate(cal,champ[2],2,tab) if tab else (False,None)
    gr,gs=build(h,b,'gate');gate_pass,gate_diag=gate(gr,champ[2],2,tab) if cal_pass else (False,None)
    held,hs=build(h,b,'held')
    parts=dict(fit=fit,cal=cal,gate=gr,held=held);summary={}
    for p,rs in parts.items():
        summary[p]={}
        for k in (1,2):
            z={m:scores(rs,m,k) for m in (*STATIC,'greedy','greedy_stop','oracle_free','oracle_paid')}
            if k==2 and tab and (p in ('fit','cal') or (p=='gate' and cal_pass) or (p=='held' and gate_pass)):z['learn']=learner_scores(rs,champ[k],k,tab)
            summary[p][str(k)]=dict(metrics={m:metric(a) for m,a in z.items()},delta_champ={m:diff(z[champ[k]],a) for m,a in z.items()},family_counts=dict(Counter(r['family'] for r in rs)))
    return dict(source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=sha256(Path(__file__).with_name('RECURRENT_VOI_PROTOCOL.md').read_bytes()).hexdigest(),champion=champ,opportunity_gate=opportunity,table=[(k,v) for k,v in sorted(tab.items())],cp_tests=tests,cal_pass=cal_pass,cal_diagnostic=cal_diag,gate_pass=gate_pass,gate_diagnostic=gate_diag,summary=summary,parts=parts,research_work=dict(fit=fs,cal=cs,gate=gs,held=hs),production_admitted=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    d=run(load_core(a.hkb_core));Path(a.output).write_text(json.dumps(d,sort_keys=True)+'\n');print(json.dumps({k:v for k,v in d.items() if k!='parts'},indent=2))
