#!/usr/bin/env python3
"""B05 sequential acquisition, observed-only policy and strongest yoked controls."""
from __future__ import annotations
import argparse, dataclasses, hashlib, json, statistics, time
from pathlib import Path
from collections import Counter
import numpy as np
from l1 import World,Query,PRI,CTX
from router_b02 import run_observed,context_diagnostics,ood_fit,ood_score,audit
from router_b03 import shifted_truth,obs_digest,source_root,fit_reliability
from router_b04 import (K,SOURCES,ROOTS,Measurement,Channel,ObservationWorld,MeasurementPort,
    pilot,fit_sources,prior_slots,path_state,source_rank,Proposal,acquire,untouched,
    quota_tokens,truth_endpoint,score,action_signature,observation_signature,pool,paired_channel_intersection)

TEMPLATES=('frontier_sweep','frontier_pair','last_diverse','late_frontier_mix','risk_pair','reverse_sweep')

def expected_step_value(w,q,step,state,ledger,pilot_agreement,sources,prior_agreement,remaining,old):
    i=step['index'];c,s,r=step['key'];depth=len(state)
    first_unknown=next((x['index']for x in state if not x['evidenced']),depth)
    unresolved=sum(not x['evidenced']for x in state)
    ms=ledger.get(step['key'],())
    values=[m for m in ms if m.value is not None]
    used_sources={m.source for m in ms};seen_roots={m.root for m in values}
    # Actual values matter: disagreement vs agreement vs no observation.
    if i>first_unknown:target_value=.015
    elif not step['evidenced']:
        target_value=5.0/(1+.15*max(0,unresolved-1))
        if i!=first_unknown:target_value*=.4
        if step['pending']:target_value*=1.1
    elif step['pending']:
        # A conflicting observed value with one vote can be resolved by a
        # genuinely new root; actual disagreement triggers this branch.
        target_value=4.2/(1+.20*(depth-1-i))
    elif not step['prior'] and step['used']:
        # Single externally proposed value; if chain is complete, another
        # root reduces error. Missing earlier/later steps take priority.
        target_value=1.1/(1+unresolved)
        if step['support']>=2:target_value*=.12
    else:
        agree=prior_agreement.get(step['key'],.90)
        # Observed graph/source pilot disagreement may indicate stale authority,
        # not necessarily a bad sensor. Only observable diagnostics are used.
        pilot_gap=max(0.,float(np.mean(sources['agreement'][c])-pilot_agreement[c]))
        risk=max(.035,1-agree)+.25*(1-float(w.coherence[c,r]))+1.25*pilot_gap
        target_value=(.35+3.0*risk)/(1+.30*(depth-1-i))
        if step['support']>=2:target_value*=.08
        elif step['support']==1:target_value*=.22
        if remaining<2 and not step['pending']:target_value*=.08
        if unresolved:target_value*=.22
    # Fresh sources can advance an unresolved slot; known root repeats
    # contribute much less because they cannot add independent corroboration.
    scores=[]
    for z in range(len(SOURCES)):
        av=float(sources['availability'][c,z]);quality=float(sources['agreement'][c,z])
        gain=target_value*av*max(0.,2*quality-1)
        if z in used_sources:gain*=.001 # same snapshot source repeat
        elif ROOTS[z] in seen_roots:gain*=.10
        # A known conflict needs independent support more than raw availability.
        if step['pending'] and ROOTS[z]not in seen_roots:gain*=1.25
        scores.append(gain)
    return scores

def choose_voi(w,q,state,ledger,sources,prior_agreement,pilot_agreement,remaining,old):
    candidates=[]
    for step in state:
        scores=expected_step_value(w,q,step,state,ledger,pilot_agreement,sources,prior_agreement,remaining,old)
        for z,g in enumerate(scores):
            candidates.append((float(g),step['index'],z))
    # Deterministic tie break favors late step only when expected value matches.
    _,i,z=max(candidates,key=lambda x:(x[0],x[1],-x[2]))
    return int(i),int(z)

def acquire_voi(w,q,base,port,sources,rootrel,pilot_agreement,mode='sequential'):
    t=time.perf_counter_ns();old,meta=prior_slots(w,q,base);actual={};masked={}
    # Read prior lineage once, not repeated unmetered risk lookup each tick.
    prior_agreement={}
    for key,(_,refs)in old.items():
        rr=[source_root(w,sid)for sid in refs];meta+=len(refs)
        prior_agreement[key]=min(rootrel.get(z,{'score':.90})['score']for z in rr)
    req=[];obs=[];geocalls=0
    for j in range(K):
        state,end,g=path_state(w,q,old,actual,sources['agreement']);geocalls+=g
        if mode=='open_loop':
            # No actual measured subject/value/absence reaches action planner.
            # Masked intended-address ledger only records attempted tokens.
            route_state,_,gg=path_state(w,q,old,masked,sources['agreement']);geocalls+=gg
            decision_ledger=masked
        else:route_state=state;decision_ledger=actual
        token=choose_voi(w,q,route_state,decision_ledger,sources,prior_agreement,pilot_agreement,K-j,old)
        i,z=token;key=state[i]['key'];m=port.measure(*key,z)
        actual.setdefault(key,[]).append(m);req.append(token);obs.append(m)
        if mode=='open_loop':
            mk=route_state[i]['key'];masked.setdefault(mk,[]).append(Measurement(f'masked-{j}',z,ROOTS[z],*mk,None))
    state,end,g=path_state(w,q,old,actual,sources['agreement']);geocalls+=g
    complete=all(x['evidenced']for x in state);used=sum(x['used']for x in state)
    changed=bool(complete and used and end!=base.answer)
    answer=end if changed else base.answer
    status='proposal_update'if changed else ('unresolved_proposal'if not complete else'based_unchanged')
    return Proposal(answer,status,changed,used,complete,tuple(req),tuple(obs),geocalls,meta,time.perf_counter_ns()-t)

def template_tokens(w,q,base,sources,rootrel,name):
    depth=len(q.roles);start=min(len(base.cert),depth-1);late=depth-1
    if name=='frontier_sweep':indices=[min(late,start+j)for j in range(K)]
    elif name=='frontier_pair':indices=[start,start,min(late,start+1),min(late,start+1)]
    elif name=='last_diverse':indices=[late]*K
    elif name=='late_frontier_mix':indices=[late,late,start,start]
    elif name=='reverse_sweep':indices=[max(0,late-j)for j in range(K)]
    elif name=='risk_pair':
        old,_=prior_slots(w,q,base);state,_,_=path_state(w,q,old,{},sources['agreement'])
        # Input-only risk ranking; no actual observations. Choose two targets.
        rr=[]
        for x in state:
            c,_,r=x['key'];risk=(2. if not x['evidenced']else 1-float(w.coherence[c,r])*float(w.coverage[c,r]))
            rr.append((risk/(1+.25*(depth-1-x['index'])),x['index']))
        ordered=[i for _,i in sorted(rr,reverse=True)]
        i,j=ordered[0],ordered[min(1,len(ordered)-1)];indices=[i,i,j,j]
    else:raise ValueError(name)
    c=q.context
    quality=sorted(range(4),key=lambda z:(-float(sources['availability'][c,z]*sources['agreement'][c,z]),z))
    distinct=[];roots=set()
    for z in quality:
        if ROOTS[z]not in roots:distinct.append(z);roots.add(ROOTS[z])
    distinct.extend(z for z in quality if z not in distinct)
    counts={};out=[]
    for i in indices:
        n=counts.get(i,0);out.append((int(i),int(distinct[min(n,len(distinct)-1)])));counts[i]=n+1
    return tuple(out)

def stratum(q,base):
    return q.context,len(q.roles),len(base.cert),base.kind

def fit_templates(fit_worlds,sources,rootrel,qcount):
    local={};global_scores={k:[0.,0.]for k in TEMPLATES};nproxy=0;requests=0
    for w in fit_worlds:
        v=ObservationWorld(w);qs=w.queries(min(192,qcount))
        for q in qs:
            if len(q.roles)==1:continue
            proxy,weight,status=audit(v,q)
            if proxy is None:continue
            nproxy+=1;base=run_observed(v,q,16);key=stratum(q,base)
            stats=local.setdefault(key,{k:[0.,0.]for k in TEMPLATES})
            for name in TEMPLATES:
                tokens=template_tokens(v,q,base,sources,rootrel,name)
                channel=Channel(w,w.gold);p=acquire(v,q,base,MeasurementPort(channel),sources,'replay',tokens)
                requests+=channel.requests
                reward=float(p.answer==proxy)
                stats[name][0]+=reward*weight;stats[name][1]+=weight
                global_scores[name][0]+=reward*weight;global_scores[name][1]+=weight
    global_mean={k:a/max(b,1e-12)for k,(a,b)in global_scores.items()}
    global_best=max(TEMPLATES,key=lambda k:(global_mean[k],-TEMPLATES.index(k)))
    selected={}
    for key,stats in local.items():
        scores={k:(a+8*global_mean[k])/(b+8)for k,(a,b)in stats.items()}
        selected[key]=max(TEMPLATES,key=lambda k:(scores[k],-TEMPLATES.index(k)))
    return dict(global_best=global_best,global_means=global_mean,selected=selected,
                proxy_queries=nproxy,measurement_requests=requests,
                strata=len(local),selected_counts=dict(Counter(selected.values())))

def suffix_yoke(qs,base,eligible,active,seed,rep):
    """Same first action, matched input stratum, whole suffix allocation."""
    rng=np.random.default_rng(seed+83737*rep+133731)
    tokens=[list(p.requests)for p in active];groups={}
    for i,q in enumerate(qs):
        if eligible[i]:groups.setdefault((*stratum(q,base[i]),active[i].requests[0]),[]).append(i)
    for indices in groups.values():
        perm=rng.permutation(len(indices))
        for i,j in zip(indices,perm,strict=True):
            tokens[i][1:]=active[indices[int(j)]].requests[1:]
    out=[tuple(x)for x in tokens]
    for i in range(len(qs)):
        if eligible[i]:assert out[i][0]==active[i].requests[0]
    def inventory(a):
        return Counter((*stratum(qs[i],base[i]),a[i][0],a[i][1:])for i in range(len(qs))if eligible[i])
    assert inventory(out)==inventory([a.requests for a in active])
    changed=sum(bool(eligible[i])and out[i][1:]!=active[i].requests[1:]for i in range(len(qs)))
    return out,dict(changed_suffixes=int(changed),eligible=int(sum(eligible)),strata=len(groups),
                    nonsingleton_queries=sum(len(v)for v in groups.values()if len(v)>1))

def scenario(w,measurement_truth,evaluation_truth,qs,base,graph_guard,source_guard,sources,rootrel,templatefit,shared=False,channel_ood=False):
    v=ObservationWorld(w);p=pilot(v,MeasurementPort(Channel(w,measurement_truth,shared,channel_ood)))
    pilot_agreement=np.asarray([float(np.mean(row[4:8]))for row in p['diag']])
    gd=ood_score(graph_guard,context_diagnostics(v));sd=ood_score(source_guard,p['diag'])
    ok=(gd<=graph_guard['threshold'])&(sd<=source_guard['threshold'])
    simple=np.asarray([len(q.roles)==1 for q in qs]);old=np.arange(len(qs))%5==0
    eligible=(~simple)&(~old)&np.asarray([ok[q.context]for q in qs])
    rows={'fixed_refine16':[untouched(b,'fixed')for b in base]};counts={};yokes=[]
    for mode in ('sequential','open_loop','static_confidence','repeat_same','fit_template','global_template'):
        channel=Channel(w,measurement_truth,shared,channel_ood);port=MeasurementPort(channel);arr=[]
        for i,(q,b) in enumerate(zip(qs,base,strict=True)):
            if not eligible[i]:arr.append(untouched(b));continue
            if mode in ('sequential','open_loop'):
                a=acquire_voi(v,q,b,port,sources,rootrel,pilot_agreement,mode)
            elif mode in ('fit_template','global_template'):
                key=stratum(q,b)
                name=templatefit['selected'].get(key,templatefit['global_best'])if mode=='fit_template'else templatefit['global_best']
                a=acquire(v,q,b,port,sources,'replay',template_tokens(v,q,b,sources,rootrel,name))
            else:a=acquire(v,q,b,port,sources,mode)
            arr.append(a)
        assert channel.requests==port.requests==int(eligible.sum())*K
        rows[mode]=arr;counts[mode]=channel.requests
    active=rows['sequential']
    for rep in range(4):
        tok=quota_tokens(qs,eligible,active,w.seed,rep)
        channel=Channel(w,measurement_truth,shared,channel_ood);port=MeasurementPort(channel)
        arr=[acquire(v,q,b,port,sources,'replay',tok[i])if eligible[i]else untouched(b)for i,(q,b)in enumerate(zip(qs,base,strict=True))]
        def quota(a):return Counter((qs[i].context,len(qs[i].roles),j,*t)for i,x in enumerate(a)for j,t in enumerate(x.requests))
        assert quota(arr)==quota(active);rows[f'quota_random_{rep}']=arr;counts[f'quota_random_{rep}']=channel.requests
        tok,info=suffix_yoke(qs,base,eligible,active,w.seed,rep);yokes.append(info)
        ch=Channel(w,measurement_truth,shared,channel_ood);port=MeasurementPort(ch)
        arr=[acquire(v,q,b,port,sources,'replay',tok[i])if eligible[i]else untouched(b)for i,(q,b)in enumerate(zip(qs,base,strict=True))]
        rows[f'suffix_yoke_{rep}']=arr;counts[f'suffix_yoke_{rep}']=ch.requests
    ch=Channel(w,measurement_truth,shared,channel_ood,null=True);port=MeasurementPort(ch)
    arr=[acquire(v,q,b,port,sources,'replay',active[i].requests)if eligible[i]else untouched(b)for i,(q,b)in enumerate(zip(qs,base,strict=True))]
    assert all(a.answer==b.answer and not a.changed for a,b in zip(arr,base,strict=True))
    rows['null_replay']=arr;counts['null_replay']=ch.requests
    for name,arr in rows.items():
        if name!='fixed_refine16':assert sum(len(a.requests)for a in arr)==K*int(eligible.sum())
        for i,(b,a)in enumerate(zip(base,arr,strict=True)):
            if not eligible[i]:assert a.answer==b.answer and not a.requests and not a.changed
    # Actual measured history changes the routing relative to masked replay.
    changed_route=sum(bool(eligible[i])and active[i].requests!=rows['open_loop'][i].requests for i in range(len(qs)))
    first_equal=sum(bool(eligible[i])and active[i].requests[0]==rows['open_loop'][i].requests[0]for i in range(len(qs)))
    assert first_equal==int(eligible.sum())
    # Freeze all outputs before hidden scoring. Measurement generator sees
    # measurement truth; policy never sees measurement/evaluation truth.
    result=dict(graph_ood=gd.tolist(),channel_ood=sd.tolist(),graph_accepted=int((gd<=graph_guard['threshold']).sum()),
        source_accepted=int((sd<=source_guard['threshold']).sum()),accepted_contexts=int(ok.sum()),
        eligible_queries=int(eligible.sum()),old_queries=int(old.sum()),simple_queries=int(simple.sum()),
        pilot_requests=p['requests'],pilot=p['rows'],yoke_info=yokes,route_changed_vs_open_loop=int(changed_route),
        same_first_vs_open_loop=int(first_equal),action_hashes={k:action_signature(z)for k,z in rows.items()},
        observation_hashes={k:observation_signature(z)for k,z in rows.items()},request_counts=counts,
        policies={k:score(w,qs,base,z,evaluation_truth,eligible,simple,old)for k,z in rows.items()},
        per_query=dict(eligible=eligible.astype(int).tolist(),
            base_correct=[int(b.answer==truth_endpoint(evaluation_truth,q))for q,b in zip(qs,base)],
            policy_correct={k:[int(a.answer==truth_endpoint(evaluation_truth,q))for q,a in zip(qs,z)]for k,z in rows.items()},
            policy_changed={k:[int(a.changed)for a in z]for k,z in rows.items()}))
    return result

def contrasts(per):
    out={};rng=np.random.default_rng(2027010247)
    for name in ('sequential','open_loop','static_confidence','fit_template','global_template'):
        for internal in ('fixed_refine16','null_replay','quota_mean','suffix_mean','static_confidence','fit_template','global_template','open_loop','repeat_same'):
            if name==internal:continue
            ds=[]
            for w in per.values():
                p=w['policies'];v=p[name]['correct']/p[name]['queries']
                prefix='quota_random_'if internal=='quota_mean'else 'suffix_yoke_'if internal=='suffix_mean'else None
                b=np.mean([r['correct']/r['queries']for k,r in p.items()if k.startswith(prefix)])if prefix else p[internal]['correct']/p[internal]['queries']
                ds.append(v-b)
            a=np.asarray(ds);boot=a[rng.integers(len(a),size=(10000,len(a)))].mean(axis=1)
            out[name+'_minus_'+internal]=dict(mean_delta=float(a.mean()),wins=int((a>1e-10).sum()),ties=int((np.abs(a)<=1e-10).sum()),
              worlds=len(a),bootstrap_world_95ci=np.quantile(boot,[.025,.975]).tolist(),per_world_delta=a.tolist())
    return out

def clean(o):
    if isinstance(o,dict):return {k:clean(v)for k,v in o.items()if k not in ('elapsed_ns','base_elapsed_ns','mean_acq_us','elapsed_seconds','sha256')}
    if isinstance(o,list):return [clean(v)for v in o]
    return o

def campaign(side=20,dim=64,qcount=384,nfit=12,nheld=12,ndrift=12,seed=2027010247):
    t=time.perf_counter();ss=np.random.SeedSequence(seed).generate_state(nfit+nheld+ndrift)
    sets=[list(map(int,ss[:nfit])),list(map(int,ss[nfit:nfit+nheld])),list(map(int,ss[nfit+nheld:]))]
    fit_graph=[];fit_pilot=[];fit_worlds=[]
    for s in sets[0]:
        w=World(s,side,dim,False);v=ObservationWorld(w);fit_worlds.append(w)
        fit_graph.append({'diag':context_diagnostics(v)});fit_pilot.append(pilot(v,MeasurementPort(Channel(w,w.gold))))
    sources=fit_sources(fit_pilot);graph_guard=ood_fit(fit_graph);source_guard=ood_fit(fit_pilot)
    rootrel,rootcounts=fit_reliability([ObservationWorld(w)for w in fit_worlds])
    templatefit=fit_templates(fit_worlds,sources,rootrel,qcount);del fit_worlds
    names=('current_independent','current_shared','stale_independent','stale_shared','stale_channel_indistinguishable','channel_ood','overt_graph_drift')
    outputs={k:{}for k in names};immutability=[]
    for s in sets[1]:
        w=World(s,side,dim,False);v=ObservationWorld(w);before=obs_digest(w)
        qs=w.queries(qcount);base=[run_observed(v,q,16)for q in qs]
        stale,_=shifted_truth(w,'hidden_correlated')
        for label,mt,et,shared,ood in (('current_independent',w.gold,w.gold,False,False),
             ('current_shared',w.gold,w.gold,True,False),('stale_independent',stale,stale,False,False),
             ('stale_shared',stale,stale,True,False),('stale_channel_indistinguishable',w.gold,stale,False,False),
             ('channel_ood',stale,stale,False,True)):
            outputs[label][str(s)]=scenario(w,mt,et,qs,base,graph_guard,source_guard,sources,rootrel,templatefit,shared,ood)
        a=outputs['current_independent'][str(s)];b=outputs['stale_channel_indistinguishable'][str(s)]
        assert a['action_hashes']==b['action_hashes'] and a['observation_hashes']==b['observation_hashes']
        assert a['per_query']['eligible']==b['per_query']['eligible'] and a['request_counts']==b['request_counts']
        assert obs_digest(w)==before;immutability.append(before)
    for s in sets[2]:
        w=World(s,side,dim,True);v=ObservationWorld(w);before=obs_digest(w)
        qs=w.queries(qcount);base=[run_observed(v,q,16)for q in qs]
        outputs['overt_graph_drift'][str(s)]=scenario(w,w.gold,w.gold,qs,base,graph_guard,source_guard,sources,rootrel,templatefit)
        assert obs_digest(w)==before;immutability.append(before)
    result=dict(scope='detached B05 sequential acquisition, observation-only inference; proposal only',
       params=dict(side=side,entities=side*side,dim=dim,queries_per_world=qcount,nfit=nfit,nheld=nheld,ndrift=ndrift,seed=seed,request_budget=K),
       seeds=dict(zip(('fit','held','drift'),sets)),fit=dict(source_rates={k:v.tolist()if isinstance(v,np.ndarray)else v for k,v in sources.items()},
       graph_threshold=graph_guard['threshold'],source_threshold=source_guard['threshold'],pilot_requests=sum(p['requests']for p in fit_pilot),
       root_agreement=rootcounts,templates={k:v for k,v in templatefit.items()if k!='selected'},
       template_selected={repr(k):v for k,v in templatefit['selected'].items()}))
    for label,per in outputs.items():
        p=pool(per);counts={};yokes=[]
        for w in per.values():
            for k in ('graph_accepted','source_accepted','accepted_contexts','eligible_queries','pilot_requests','simple_queries','old_queries','route_changed_vs_open_loop','same_first_vs_open_loop'):
                counts[k]=counts.get(k,0)+w[k]
            yokes.extend(w['yoke_info'])
        result[label]=dict(worlds=per,pooled=p,counts=counts,paired_contrasts=contrasts(per),
             quota_mean_accuracy=float(np.mean([v['accuracy']for k,v in p.items()if k.startswith('quota_random_')])),
             suffix_mean_accuracy=float(np.mean([v['accuracy']for k,v in p.items()if k.startswith('suffix_yoke_')])),
             suffix_changed=sum(z['changed_suffixes']for z in yokes),suffix_eligible=sum(z['eligible']for z in yokes),
             suffix_nonsingleton=sum(z['nonsingleton_queries']for z in yokes))
    result['indistinguishable_worlds']=len(sets[1]);result['immutable_graph_digests']=immutability
    result['elapsed_seconds']=time.perf_counter()-t
    result['sha256']=hashlib.sha256(json.dumps(clean(result),sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return result

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--side',type=int,default=20);a.add_argument('--dim',type=int,default=64);a.add_argument('--queries',type=int,default=384)
    a.add_argument('--fit-worlds',type=int,default=12);a.add_argument('--held-worlds',type=int,default=12);a.add_argument('--drift-worlds',type=int,default=12)
    a.add_argument('--seed',type=int,default=2027010247);a.add_argument('--out',type=Path,default=Path('confirm.json'));z=a.parse_args()
    r=campaign(z.side,z.dim,z.queries,z.fit_worlds,z.held_worlds,z.drift_worlds,z.seed)
    z.out.write_text(json.dumps(r,sort_keys=True,separators=(',',':'))+'\n')
    print('FIT templates',r['fit']['templates'])
    for label in ('current_independent','current_shared','stale_independent','stale_shared','stale_channel_indistinguishable','channel_ood','overt_graph_drift'):
        v=r[label];print(label,v['counts'],'yoke changed',v['suffix_changed'],'/',v['suffix_eligible'])
        for k,p in v['pooled'].items():
            if k.startswith(('quota_random_','suffix_yoke_')):continue
            print(k,'acc',round(p['accuracy'],6),'fix',p['wrong_to_right'],'regress',p['right_to_wrong'],'requests',p['requests'])
        print('quota',v['quota_mean_accuracy'],'suffix',v['suffix_mean_accuracy'])
    print('sha256',r['sha256'],'elapsed',r['elapsed_seconds'])
if __name__=='__main__':main()
