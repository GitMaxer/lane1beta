"""Finite explicit current hypothetical branch possibility, actual recurrent reveals."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
from collections import Counter,defaultdict
from dataclasses import replace
from itertools import combinations
from fractions import Fraction as F
from time import perf_counter_ns
from benchmark_recurrent_voi import (load_core,bind_hkb_read,fixture,read_mode,choose as old_choose,feature_mode,STATIC as OLD_STATIC,FAMILIES,GOALS,CAP,FEATURE_CAP,ACTION_FEE,S,OWNER,CB,FULL,caller_catalog_pin,upper_cp,lower_cp,metric,diff,rank)
from experiments.knowledge_core_unification.goa_yellow.regular_hypothetical import Proposal,minimal_hypothetical_completion
from experiments.knowledge_core_unification.goa_yellow.hypothetical_conflicts import minimal_hypothetical_conflicts
from experiments.knowledge_core_unification.goa_yellow.benchmark_hypothetical_oracle import literal_oracle
SPLITS={'fit':851101,'cal':852101,'gate':853101,'held':854101}
STATE_CAP=131072;SOLVER_CAP=32768
INFO_STATIC=('info_minimax','info_optimistic','info_pair','info_robust_pair')
STATIC=(*OLD_STATIC,*INFO_STATIC)

def vocabulary(shift):
    return {'N':('r','A','B','C','D','E',*(f'x{i}' for i in range(10 if shift else 4))),
            'V':tuple(f'v{i}' for i in range(6)),'Flag':('yes','no')}

class Limit(Exception):pass

def information(b,w,q,laws,offers,current_values,rich_cost,availability,rich_fee,vocab,stats,audit_pairs):
    """No provider access here: finite caller typed hypothesis universe only."""
    used=0;limit=STATE_CAP-rich_cost-availability-rich_fee-FEATURE_CAP
    def pay(n=1):
        nonlocal used
        if n>limit-used:raise Limit('information_work_limit')
        used+=n
    def finish(ok,reason,features=None,**meta):
        return dict(complete=ok,reason=reason,work=used,features=features or [],**meta)
    if not offers or set(GOALS)<=set(current_values):return finish(True,'no_information_needed',[])
    try:
        # Validate/construct explicit known objects from predeclared caller roster.
        ps=[];ids=[];slot_by={}
        for i,(a,p,t) in enumerate(offers):
            pay(3);assert t in vocab
            group=[]
            for j,obj in enumerate(vocab[t]):
                pay(3);assert w.entities.get(obj)==t
                pr=Proposal(f'a{i}v{j}',a,p,obj);ps.append(pr);group.append(pr.id);slot_by[pr.id]=i
            ids.append(tuple(group))
        if len(ps)>64:return finish(False,'finite_proposal_cap')
        ps=tuple(ps);pmap={p.id:p for p in ps};pay(len(ps))
        grant=min(SOLVER_CAP,limit-used)
        if grant<=0:return finish(False,'pin_information_budget')
        try:pin,pc=caller_catalog_pin(b,w,laws,owner=OWNER,context=S,budget=replace(CB,max_work_units=grant))
        except ValueError:pay(grant);return finish(False,'hypothetical_pin_deferred')
        pay(pc)
        grant=min(SOLVER_CAP,limit-used)
        if grant<=0:return finish(False,'conflict_family_budget')
        conf=minimal_hypothetical_conflicts(b,w,pin,q,laws,target=GOALS[0],proposals=ps,total_work_units=grant,declared_universe=True,budget=FULL,method='symbolic')
        pay(conf.work);stats['conflict_calls']+=1
        assert not conf.execution_permitted and not conf.write_permitted and not conf.hkb_support_qualified and not conf.global_unsat_claim and conf.finite_declared_universe_only
        if not conf.complete:return finish(False,'conflict_family:'+conf.reason)
        conflicts={frozenset(x.proposal_ids) for x in conf.incompatible};pay(len(conflicts))
        assert all(k and k<=pmap.keys() for k in conflicts)
        singleton={i:set() for i in pmap};pairs=defaultdict(set);absent=tuple(g for g in GOALS if g not in current_values)
        plan_count=0;rejected=0
        for g in absent:
            grant=min(SOLVER_CAP,limit-used)
            if grant<=0:return finish(False,'completion_family_budget')
            r=minimal_hypothetical_completion(b,w,pin,q,laws,target=g,proposals=ps,total_work_units=grant,declared_universe=True,budget=FULL,method='symbolic')
            pay(r.work);stats['completion_calls']+=1
            assert not r.execution_permitted and not r.write_permitted and not r.hkb_support_qualified and not r.possible_worlds_complete and r.finite_declared_universe_only
            if not r.complete:return finish(False,'completion_family:'+r.reason)
            plan_count+=len(r.plans);rejected+=len(r.rejected_conflict_masks)
            for x in r.plans:
                pay(1+len(x.proposal_ids));k=frozenset(x.proposal_ids);assert k and k<=pmap.keys() and not x.requires_fit_revalidation
                if len(k)==1:singleton[next(iter(k))].add(g)
                elif len(k)==2:
                    a,c=tuple(k)
                    if slot_by[a]!=slot_by[c]:pairs[k].add(g)
        # Exact conflicting singleton/pair subset filter from independent
        # complete conflict family. Larger masks cannot constrain <=2 actions.
        forbidden1={next(iter(x)) for x in conflicts if len(x)==1};forbidden2={x for x in conflicts if len(x)==2}
        pay(len(forbidden1)+len(forbidden2)+len(ps))
        features=[]
        for i,group in enumerate(ids):
            single=[];pairmax=[];rob=[]
            for a in group:
                pay(2)
                one=len(singleton[a]) if a not in forbidden1 else 0
                single.append(one);best=one;robust=one
                for j,others in enumerate(ids):
                    if i==j:continue
                    local=[]
                    for c in others:
                        pay(4)
                        k=frozenset((a,c))
                        if a in forbidden1 or c in forbidden1 or k in forbidden2:gain=0
                        else:gain=len(singleton[a]|singleton[c]|pairs.get(k,set()))
                        local.append(gain)
                    best=max(best,max(local,default=0));robust=max(robust,min(local,default=0))
                pairmax.append(best);rob.append(robust)
            pay(len(group)+5)
            features.append(dict(single_min=min(single),single_max=max(single),singleton_positive=sum(v>0 for v in single),proposals=len(group),
                                 pair_possible_max=max(pairmax),pair_possible_min_over_first=min(pairmax),restricted_robust_pair=min(rob)))
        # Test-only independent literal overlays; no provider row values.
        for pr in ps:
            for g in absent:
                actual=literal_oracle(w,q,laws,g,(pr,))
                assert actual==(g in singleton[pr.id] and pr.id not in forbidden1)
                stats['external_singleton_checks']+=1
        if audit_pairs:
            for a,c in combinations(ps,2):
                if slot_by[a.id]==slot_by[c.id]:continue
                k=frozenset((a.id,c.id))
                expected=set() if a.id in forbidden1 or c.id in forbidden1 or k in forbidden2 else singleton[a.id]|singleton[c.id]|pairs.get(k,set())
                for g in absent:
                    assert literal_oracle(w,q,laws,g,(a,c))==(g in expected)
                    stats['external_pair_checks']+=1
        return finish(True,'complete_finite_declared_hypothetical_families',features,proposal_count=len(ps),plans=plan_count,conflicts=len(conflicts),rejected_completion_masks=rejected,distinct_slot_pair_supports=len(pairs))
    except Limit as e:return finish(False,str(e))

def state(b,w,provider,q,laws,removed,depth,stats,vocab,audit_pairs=False):
    modes={m:read_mode(b,w,q,laws,m) for m in ('cheap','rich')};stats['query_modes']+=2;stats['work']+=sum(z['work'] for z in modes.values())
    valid=[z for z in modes.values() if z['complete']]
    strip=lambda z:{k:v for k,v in z.items() if k not in ('keys','causes','values')}
    if not valid:return dict(modes={m:strip(z) for m,z in modes.items()},quality=0,actions=[],availability_work=0,cheap_fee=0,rich_fee=0,info=dict(complete=False,work=0,features=[],reason='unqualified_current'))
    z=valid[0]
    if len(valid)==2:assert modes['cheap']['keys']==modes['rich']['keys'] and modes['cheap']['values']==modes['rich']['values']
    quality=z['quality'];offers=[];avail=1
    for a,p,t in z['keys']:
        avail+=3;rows=provider.lookup(S,a,p)
        if len(rows)!=1 or rows[0].key not in removed:continue
        row=rows[0];avail+=5
        assert w.lookup(S,a,p)==() and row.key not in w.records and w.entities[row.obj]==t and p in ('e','f','j','t','g')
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
    if depth and modes['rich']['complete']:
        info=information(b,w,q,laws,offers,z['values'],modes['rich']['work'],avail,rich_fee,vocab,stats,audit_pairs)
        stats['work']+=info['work'];stats['info_attempts']+=1
        if info['complete']:stats['info_complete']+=1
        if info['complete'] and offers:
            assert len(info['features'])==len(actions)
            for a,f in zip(actions,info['features']):a['features'].update(f)
    else:info=dict(complete=False,work=0,features=[],reason='leaf_or_current_unqualified')
    n=dict(modes={m:strip(z) for m,z in modes.items()},quality=quality,actions=actions,availability_work=avail,cheap_fee=cheap_fee,rich_fee=rich_fee,info=info)
    if not depth:return n
    for i,(key,a) in enumerate(zip(offers,actions)):
        u,p,t=key;assert w.lookup(S,u,p)==()
        row,=provider.lookup(S,u,p);assert row.key in removed
        bef=w.version;tm=perf_counter_ns();nw=w.revise(add=(row,));wall=perf_counter_ns()-tm
        assert w.version==bef and nw.version!=bef and nw.lookup(S,u,p)==(row,) and row.obj in vocab[t]
        assert len(nw.records)==len(w.records)+1 and all(nw.records[k]==v for k,v in w.records.items()) and w.schema==nw.schema
        stats['census_rows']+=len(w.records)+1;stats['revision_wall_ns']+=wall;stats['reveals']+=1;stats['work']+=ACTION_FEE
        nxt=state(b,nw,provider,q,laws,removed,depth-1,stats,vocab,False)
        if any(z['complete'] for z in nxt['modes'].values()):
            delta=nxt['quality']-quality;assert delta>=0
            if info['complete'] and info['features']:
                f=a['features']
                if not f['single_min']<=delta<=f['single_max']:
                    stats['bound_errors']+=1;a['conditional_bound_error']=dict(actual=delta,lower=f['single_min'],upper=f['single_max'])
        a.update(external=ACTION_FEE,child=nxt)
    return n

def info_mode(name):return name.startswith('info_') or name in ('oracle_paid','learn')
def choose(n,name,seed,stage,left):
    if not n['actions']:return None
    if not info_mode(name):return old_choose(n,name,seed,stage)
    if not n['info']['complete']:return old_choose(n,'cheap_unlock',seed,stage)
    def key(i):
        f=n['actions'][i]['features']
        # All values are finite conditional potential, never probability.
        if name=='info_minimax':return -f['single_min'],-f['single_max'],-f['terminal_cause'],i
        if name=='info_optimistic':return -f['single_max'],-f['single_min'],-f['terminal_cause'],i
        if name=='info_pair':return (-(f['pair_possible_max'] if left==2 else f['single_max']),-f['single_max'],-f['single_min'],i)
        if name=='info_robust_pair':return (-(f['restricted_robust_pair'] if left==2 else f['single_min']),-f['single_min'],-f['single_max'],i)
        raise ValueError(name)
    return min(range(len(n['actions'])),key=key)

def cost(n,name,planning):
    if not planning:
        z=n['modes']['cheap'] if n['modes']['cheap']['complete'] else n['modes']['rich']
        return z['work'],z['complete']
    if info_mode(name):
        z=n['modes']['rich']
        if not z['complete']:return z['work']+n['modes']['cheap']['work']+n['availability_work']+n['cheap_fee'],n['modes']['cheap']['complete']
        extra=4+2*len(n['actions']) if name=='learn' else 1+len(n['actions'])
        return z['work']+n['availability_work']+n['rich_fee']+n['info']['work']+extra,True
    mode=feature_mode(name);z=n['modes'][mode]
    if not z['complete']:return z['work'],False
    fee=0 if name=='oracle_free' else n['rich_fee'] if mode=='rich' else n['cheap_fee']
    return z['work']+n['availability_work']+fee,True

def play(node,name,k,seed,*,override=None,continuation=None):
    def go(n,left,stage):
        if not left:
            work,ok=cost(n,name,False);return n['quality'] if ok else 0,work,()
        nm=continuation if stage and continuation is not None else name
        base,ok=cost(n,nm,True);assert base<=STATE_CAP
        if not ok:return 0,base,()
        q=n['quality']
        if q==len(GOALS) or not n['actions']:return q,base,()
        if nm.startswith('oracle'):
            options=[(q,base,())]
            for i,a in enumerate(n['actions']):
                q2,c,s=go(a['child'],left-1,stage+1);options.append((q2,base+a['external']+c,(i,)+s))
            return min(options,key=lambda x:(-x[0],x[1],x[2]))
        i=override if stage==0 and override is not None else choose(n,nm,seed,stage,left)
        if i is None:return q,base,()
        a=n['actions'][i];q2,c,s=go(a['child'],left-1,stage+1);return q2,base+a['external']+c,(i,)+s
    q,w,s=go(node,k,0);assert w<=(k+1)*STATE_CAP+k*ACTION_FEE
    return dict(quality=q,gain=q-node['quality'],work=w,path=s,steps=len(s))

def build(h,b,part):
    rs=[];stats=Counter()
    for i in range(64):
        seed=SPLITS[part]+i*17;fam=random.Random(seed+7993).choice(FAMILIES);shift=part=='held'
        w,p,q,ls,removed=fixture(h,seed,fam,shift);before=w.version;tree=state(b,w,p,q,ls,removed,2,stats,vocabulary(shift),i%4==0);assert w.version==before
        rs.append(dict(seed=seed,family=fam,tree=tree))
    return rs,dict(stats)

def scores(rs,m,k):return [(r['seed'],r['family'],play(r['tree'],m,k,r['seed'])) for r in rs]

def bucket(f,k):
    return (k,f['role'],f['single_min'],f['single_max'],f['pair_possible_max'],f['restricted_robust_pair'],f['quality'],min(3,f['menu']))
def fit_table(rows,champ,k):
    groups=defaultdict(lambda:defaultdict(list))
    for r in rows:
        n=r['tree']
        if not n['info']['complete']:continue
        for i,a in enumerate(n['actions']):
            z=play(n,'info_optimistic',k,r['seed'],override=i,continuation=champ)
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
        n=r['tree'];base=choose(n,champ,r['seed'],0,k);switched=False
        if base is not None and n['info']['complete']:
            bb=tab.get(bucket(n['actions'][base]['features'],k));opts=[]
            for i,a in enumerate(n['actions']):
                t=tab.get(bucket(a['features'],k))
                if bb and t and t['lower']>bb['upper']:opts.append((-(t['lower']-bb['upper']),i))
            if opts:base=min(opts)[1];switched=True
        if base is not None:
            # Force first action under actual info-paid participant, fixed
            # second-stage continuation; no inferred outcome features.
            z=play(n,'info_optimistic',k,r['seed'],override=base,continuation=champ);z['work']+=3+len(n['actions'])
            assert z['work']<=(k+1)*STATE_CAP+k*ACTION_FEE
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
    opportunity=not (fs.get('bound_errors',0) or cs.get('bound_errors',0)) and all((lambda d:d['gain']>=3 and d['matched_work_increase']<=.05)(diff(scores(rs,champ[2],2),scores(rs,'oracle_paid',2))) for rs in (fit,cal))
    tab,tests=fit_table(fit,champ[2],2) if opportunity else ({},0)
    cal_pass,cal_diag=gate(cal,champ[2],2,tab) if tab else (False,None)
    gr,gs=build(h,b,'gate');gate_pass,gate_diag=gate(gr,champ[2],2,tab) if cal_pass and not gs.get('bound_errors',0) else (False,None)
    held,hs=build(h,b,'held');parts=dict(fit=fit,cal=cal,gate=gr,held=held);summary={}
    for p,rs in parts.items():
        summary[p]={}
        for k in (1,2):
            z={m:scores(rs,m,k) for m in (*STATIC,'greedy','greedy_stop','oracle_free','oracle_paid')}
            if k==2 and tab and (p in ('fit','cal') or (p=='gate' and cal_pass) or (p=='held' and gate_pass)):z['learn']=learner_scores(rs,champ[k],k,tab)
            summary[p][str(k)]=dict(metrics={m:metric(a) for m,a in z.items()},delta_champ={m:diff(z[champ[k]],a) for m,a in z.items()},family_counts=dict(Counter(r['family'] for r in rs)))
    return dict(source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=sha256(Path(__file__).with_name('RECURRENT_INFO_VOI_PROTOCOL.md').read_bytes()).hexdigest(),champion=champ,opportunity_gate=opportunity,table=[(k,v) for k,v in sorted(tab.items())],cp_tests=tests,cal_pass=cal_pass,cal_diagnostic=cal_diag,gate_pass=gate_pass,gate_diagnostic=gate_diag,summary=summary,parts=parts,research_work=dict(fit=fs,cal=cs,gate=gs,held=hs),production_admitted=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    d=run(load_core(a.hkb_core));Path(a.output).write_text(json.dumps(d,sort_keys=True)+'\n');print(json.dumps({k:v for k,v in d.items() if k!='parts'},indent=2))
