"""Fresh detached recurrent feature-computation portfolio; no model fit."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
from collections import Counter
from dataclasses import replace
from benchmark_recurrent_voi import (load_core,bind_hkb_read,fixture,read_mode,choose as old_choose,feature_mode,STATIC as OLD_STATIC,FAMILIES,GOALS,CAP,FEATURE_CAP,ACTION_FEE,S,OWNER,CB,FULL,caller_catalog_pin,metric,diff,rank)
from benchmark_recurrent_info_voi import vocabulary
from experiments.knowledge_core_unification.goa_yellow.regular_hypothetical import Proposal
from experiments.knowledge_core_unification.goa_yellow.regular_goal_overlays_REVERSE_V3 import evaluate_hypothetical_goal_overlays
SPLITS={'fit':861101,'cal':862101,'gate':863101,'held':864101}
STATE_CAP=65536
INFO=('full_minimax','full_optimistic','targeted','recursive_only','selective','second_only')
STATIC=(*OLD_STATIC,*INFO,'stop')
def acquire(b,w,q,laws,offers,vocab,subset,limit,stats):
    if not subset:return dict(work=0,complete=True,ranges={},reason='empty_subset')
    used=0
    def pay(n):
        nonlocal used
        if n>limit-used:raise OverflowError
        used+=n
    def finish(ok,reason,ranges={}):
        return dict(work=used,complete=ok,ranges=ranges,reason=reason)
    try:
        ps=[]
        for i in subset:
            a,p,t=offers[i];pay(3)
            for j,obj in enumerate(vocab[t]):
                pay(3);assert w.entities.get(obj)==t
                ps.append(Proposal(f'a{i}v{j}',a,p,obj))
        if len(ps)>64:return finish(False,'proposal_cap')
        try:pin,pc=caller_catalog_pin(b,w,laws,owner=OWNER,context=S,budget=replace(CB,max_work_units=limit-used))
        except ValueError:pay(limit-used);return finish(False,'pin_deferred')
        pay(pc)
        r=evaluate_hypothetical_goal_overlays(b,w,pin,q,laws,targets=GOALS,proposals=tuple(ps),declared_universe=True,total_work_units=max(0,limit-used-4*len(subset)),method='packed_reverse',evidence='membership',budget=FULL)
        pay(r.work);stats['overlay_calls']+=1
        assert not r.execution_permitted and not r.write_permitted and not r.hkb_support_qualified and not r.possible_worlds_complete and r.finite_declared_universe_only
        if not r.complete:return finish(False,r.reason)
        assert not r.requires_fit_revalidation and not r.pairs
        by={(x.subject,x.predicate):x for x in r.singleton_ranges};rr={}
        for i in subset:
            pay(4);a,p,t=offers[i];x=by[a,p];assert x.alternative_count==len(vocab[t])
            rr[i]=(x.min_new_goals_valid if not x.conflicting_count else 0,x.max_new_goals_valid or 0)
            assert rr[i][0] is not None
        stats['overlay_complete']+=1;stats['overlay_alternatives']+=len(ps)
        return finish(True,r.reason,rr)
    except OverflowError:return finish(False,'feature_limit')
def feature_plans(b,w,q,laws,offers,vocab,n,stats,seed,stage):
    R=len(GOALS)-n['quality'];m=len(offers);coarse=[(0,min(1,R) if p=='t' else R) for a,p,t in offers]
    base=old_choose(n,'cheap_unlock',seed,stage)
    cache={}
    def calc(subset,limit):
        key=tuple(sorted(subset)),limit
        if key not in cache:cache[key]=acquire(b,w,q,laws,offers,vocab,*key,stats)
        return cache[key]
    out={}
    cap=STATE_CAP-n['modes']['cheap']['work']-n['availability_work']-n['cheap_fee']-FEATURE_CAP
    for name in INFO:
        mode='selective' if name=='second_only' else name
        ranges=list(coarse);spent=0;calls=[]
        def ask(ii):
            nonlocal spent
            result=calc(ii,cap-spent);spent+=result['work'];calls.append(result)
            if result['complete']:
                for i,x in result['ranges'].items():
                    assert 0<=x[0]<=x[1]<=coarse[i][1]
                    ranges[i]=x
        if m<=1 or not R or (name=='second_only' and stage==0):
            selected=base;fee=1
        else:
            fee=4+3*m
            if mode.startswith('full'):ask(range(m))
            elif mode=='targeted':
                challenger=min((i for i in range(m) if i!=base),key=lambda i:(-coarse[i][1],i))
                ask((base,challenger))
            elif mode=='recursive_only' and R>=2:ask(tuple(i for i,(_,p,_) in enumerate(offers) if p!='t'))
            elif mode=='selective' and R>=2:
                ask((base,));best=max(x[0] for x in ranges)
                challengers=tuple(i for i in range(m) if i!=base and coarse[i][1]>best)
                if challengers and cap-spent>0:ask(challengers)
                fee+=2*m
            if not calls:selected=base
            elif stage==1 and max(x[1] for x in ranges)==0:selected=None
            else:
                selected=min(range(m),key=lambda i:(-ranges[i][1],-ranges[i][0],i!=base,i) if mode=='full_optimistic' else (-ranges[i][0],-ranges[i][1],i!=base,i))
        assert spent+fee<=cap+FEATURE_CAP
        out[name]=dict(index=selected,feature_work=spent+fee,calls=calls,ranges=ranges)
    stats['feature_research_work']+=sum(v['work'] for v in cache.values())
    return out,coarse
def state(b,w,provider,q,laws,removed,depth,stats,vocab,seed):
    modes={m:read_mode(b,w,q,laws,m) for m in ('cheap','rich')};stats['query_modes']+=2;stats['proof_research_work']+=sum(z['work'] for z in modes.values())
    strip=lambda z:{k:v for k,v in z.items() if k not in ('keys','causes','values')}
    valid=[z for z in modes.values() if z['complete']]
    n=dict(modes={m:strip(z) for m,z in modes.items()},quality=0,actions=[],availability_work=0,cheap_fee=0,rich_fee=0,plans={})
    if not valid:return n
    z=valid[0]
    if len(valid)==2:assert modes['cheap']['keys']==modes['rich']['keys'] and modes['cheap']['values']==modes['rich']['values']
    quality=z['quality'];offers=[];avail=1
    if not depth:
        n['quality']=quality
        return n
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
    n.update(quality=quality,actions=actions,availability_work=avail,cheap_fee=cheap_fee,rich_fee=rich_fee)
    if modes['cheap']['complete']:n['plans'],coarse=feature_plans(b,w,q,laws,offers,vocab,n,stats,seed,2-depth)
    else:coarse=[]
    for i,((u,p,t),a) in enumerate(zip(offers,actions)):
        row,=provider.lookup(S,u,p);assert row.key in removed and row.obj in vocab[t]
        bef=w.version;nw=w.revise(add=(row,));assert w.version==bef and nw.version!=bef and nw.lookup(S,u,p)==(row,)
        assert len(nw.records)==len(w.records)+1 and all(nw.records[k]==v for k,v in w.records.items()) and w.schema==nw.schema
        stats['reveals']+=1;stats['census_rows']+=len(w.records)+1
        nxt=state(b,nw,provider,q,laws,removed,depth-1,stats,vocab,seed)
        if any(z['complete'] for z in nxt['modes'].values()):
            delta=nxt['quality']-quality;assert delta>=0
            if coarse:assert coarse[i][0]<=delta<=coarse[i][1]
            for plan in n['plans'].values():
                lo,hi=plan['ranges'][i];assert lo<=delta<=hi
                stats['actual_range_checks']+=1
        a.update(external=ACTION_FEE,child=nxt)
    return n
def play(n,name,k,seed):
    def go(n,left,stage):
        if not left:
            z=n['modes']['cheap'] if n['modes']['cheap']['complete'] else n['modes']['rich']
            return (n['quality'] if z['complete'] else 0,z['work'],())
        mode='rich' if name.startswith('rich') else 'cheap';z=n['modes'][mode]
        if not z['complete']:return 0,z['work'],()
        q=n['quality'];cost=z['work']
        if name=='stop':return q,cost,()
        cost+=n['availability_work']+(0 if name=='oracle_free' else n[mode+'_fee'])
        if q==3 or not n['actions']:return q,cost,()
        if name=='oracle_free':
            opts=[(q,cost,())]
            for i,a in enumerate(n['actions']):
                q2,c,s=go(a['child'],left-1,stage+1);opts.append((q2,cost+a['external']+c,(i,)+s))
            return min(opts,key=lambda x:(-x[0],x[1],x[2]))
        if name in INFO:
            p=n['plans'][name];cost+=p['feature_work'];i=p['index']
        else:i=old_choose(n,name,seed,stage)
        assert cost<=STATE_CAP
        if i is None:return q,cost,()
        a=n['actions'][i];q2,c,s=go(a['child'],left-1,stage+1)
        return q2,cost+a['external']+c,(i,)+s
    q,w,s=go(n,k,0);assert w<=(k+1)*STATE_CAP+k*ACTION_FEE
    return dict(quality=q,gain=q-n['quality'],work=w,path=s,steps=len(s))
def run(h,parts):
    b=bind_hkb_read(h.read);all_rows={};stats0={}
    for part in parts:
        rs=[];stats=Counter()
        for i in range(64):
            seed=SPLITS[part]+i*17;fam=random.Random(seed+7993).choice(FAMILIES)
            w,p,q,ls,removed=fixture(h,seed,fam,part=='held');before=w.version;tree=state(b,w,p,q,ls,removed,2,stats,vocabulary(part=='held'),seed);assert w.version==before
            rs.append(dict(seed=seed,family=fam,tree=tree))
        all_rows[part]=rs;stats0[part]=dict(stats)
        print(part,stats,flush=True)
    summ={};champ={}
    for part,rs in all_rows.items():
        summ[part]={}
        for k in (1,2):
            z={m:[(r['seed'],r['family'],play(r['tree'],m,k,r['seed'])) for r in rs] for m in (*STATIC,'oracle_free')}
            z['portfolio']=[min((z[m][i] for m in STATIC),key=lambda a:(-a[2]['quality'],a[2]['work'])) for i in range(len(rs))]
            if part=='fit':champ[k]=min(STATIC,key=lambda m:(rank(z[m]),m))
            c=champ.get(k,'cheap_unlock')
            summ[part][str(k)]=dict(metrics={m:metric(a) for m,a in z.items()},delta_champ={m:diff(z[c],a) for m,a in z.items()},family_counts=dict(Counter(r['family'] for r in rs)))
    return dict(source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=sha256(Path(__file__).with_name('RECURRENT_SELECTIVE_FEATURE_PROTOCOL.md').read_bytes()).hexdigest(),champion=champ,summary=summ,parts=all_rows,research_work=stats0,production_admitted=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output',required=True);p.add_argument('--part',choices=tuple(SPLITS),action='append');a=p.parse_args()
    d=run(load_core(a.hkb_core),a.part or SPLITS);Path(a.output).write_text(json.dumps(d,sort_keys=True)+'\n');print(json.dumps({k:v for k,v in d.items() if k!='parts'},indent=2))
