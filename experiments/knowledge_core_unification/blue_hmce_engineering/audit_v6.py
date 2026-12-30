"""Predeclared structural experiments; exact crossed sources, synthetic base query only."""
import argparse,json,math
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from crossed_panel import inventory,composition_inventory,factors,relation_eval
from candidate_v5 import CandidateConfig,CrossedCandidateV5
from trajectory_v6 import RoleTrajectoryV6,TrajectoryConfig,balanced_windows,common_support
from typed_geometry import unit,sha,canon
SEEDS=(3643,3659,3671)

def per_dest(chart,model,rows,fit):
    means=chart._center_reference(model,fit);out={}
    for dest,(ym,pm,var)in means.items():
        by=defaultdict(list)
        for row in rows:
            pred=chart._prediction(model,row,dest)
            if pred is None:continue
            z=(row.vectors[dest]-ym)-(pred-pm)
            by[row.obs.source_id].append(float(z@z)/var)
        if by:out[dest]=float(np.mean([np.mean(v)for v in by.values()]))
    return out

def chart_diagnose(candidate,window):
    chart=candidate._chart;rows=chart._rows();out=[]
    matched=chart._fit_rows(rows,chart._local_budget) # equal cap diagnostic, not new admission authority
    for rec in chart.summary()['eligible_candidates']:
        key=rec['route'];rs=[r for r in rows if chart._row_window(r)==window and chart.route(r.obs)==key]
        fit=[r for r in rs if r.split=='fit'];cal=[r for r in rs if r.split=='cal']
        if not fit or not cal:continue
        local=chart._fit_rows(rs,chart._local_budget,strip_context=True)
        out.append(dict(gate=rec,cap_shared=chart._shared_budget,cap_local=chart._local_budget,
                        coefficients_shared=chart._shared.summary()['parameters']['adaptive'],
                        coefficients_local=local.summary()['parameters']['adaptive'],
                        coefficients_matched_shared=matched.summary()['parameters']['adaptive'],
                        per_dest_shared=per_dest(chart,chart._shared,cal,fit),
                        per_dest_local=per_dest(chart,local,cal,fit),
                        per_dest_matched_shared=per_dest(chart,matched,cal,fit)))
    return out

def pairs(rows):
    v=[(s,{f.name:f.value(s.raw)for f in factors(s.raw)})for s in rows]
    by=defaultdict(list)
    for i,(a,av)in enumerate(v):
        for b,bv in v[i+1:]:
            delta=[k for k in av if av[k]!=bv[k]]
            if len(delta)==1:by[delta[0]].append((a,b))
    return by

def compare_pairs(by,encode):
    out={}
    for factor,ps in by.items():
        ds=[];norms=[]
        for a,b in ps:
            x,y=encode(a),encode(b)
            ds.append(float(1-np.clip(unit(x)@unit(y),-1,1)));norms.append(float(np.linalg.norm(x-y)))
        out[factor]={'pairs':len(ps),'cosine_distance_mean':float(np.mean(ds)),'cosine_distance_min':float(np.min(ds)),
            'cosine_distance_max':float(np.max(ds)),'l2_mean':float(np.mean(norms)),'exact':sum(n==0 for n in norms)}
    return out

def v5_vector(m,s):
    from crossed_panel import observations
    rs=[m._chart._shared.encode(o,None,'adaptive')for o in observations(s)]
    return np.mean([r.typed.astype(float)[i]*sign for r,(i,sign)in zip(rs,m._bindings)],axis=0)

def structural(seed,phase):
    train=[s for s in inventory(phase)if s.split in ('fit','cal')]
    v5=CrossedCandidateV5(CandidateConfig(enabled=True,allow_shared_fallback=True,seed=seed))
    v6=RoleTrajectoryV6(TrajectoryConfig(enabled=True,allow_transport=True,seed=seed))
    diagnostic=[]
    for i,w in enumerate(balanced_windows(train)):
        v5.observe_window(w,i);v6.observe_window(w,i)
        diagnostic.append({'window':i,'v5_balanced':chart_diagnose(v5,i),'v6_common_coordinate':chart_diagnose(v6.support,i)})
    held=[s for s in inventory(phase)if s.split=='heldout'];by=pairs(held)
    # cache to avoid repeatedly encoding exact same detached sources
    cache={s.source_id:{'v5':v5_vector(v5,s),'v6':v6.diagnostic(s.raw)[0],'global_sham':v6.diagnostic(s.raw,mode='global_sham')[0],
                            'source_scramble':v6.diagnostic(s.raw,mode='source_scramble')[0]}for s in held}
    heldresults={a:compare_pairs(by,lambda s:cache[s.source_id][a])for a in ('v5','v6','global_sham','source_scramble')}
    # Native boundary mechanical only: no physical input or output. Explicit sidecar remains stock.
    q=np.random.default_rng(np.random.SeedSequence([seed,378 if phase=='A'else 379])).normal(size=64).astype(np.float32)
    n=Counter();errors=[];receipts=[]
    for s in (*inventory(phase),*composition_inventory(phase)):
        a=v6.transport(s.raw,q,'candidate');b=v6.transport(s.raw,q,'global_sham');c=v6.transport(s.raw,q,'source_scramble');d=v6.transport(s.raw,q,'sidecar')
        assert d.vector_bytes==q.tobytes() and d.angle==0
        if a.chart=='stock':assert a.vector_bytes==b.vector_bytes==c.vector_bytes==q.tobytes()
        else:
            assert a.geometry_bytes==d.geometry_bytes and a.anchor_sha==b.anchor_sha==c.anchor_sha
            errors.append((max(abs(x.norm-d.norm)for x in (a,b,c)),max(abs(x.angle-.25)for x in (a,b,c))))
        n[f'{s.split}:{a.source_status}']+=1
        receipts.append({'source':s.source_id,'raw_sha':s.digest,'source_split':s.split,'status':a.source_status,
                         'candidate':a.digest,'global_sham':b.digest,'source_scramble':c.digest,'sidecar':d.digest,'geometry_sha':a.geometry_sha})
    # Known relation paraphrases separately: canonical core excluding independently observed question/context.
    from crossed_panel import relation_key
    comp={}
    sl=v6.config.layout.slices();kept=sl['fact_role'].stop
    for kind,rs in relation_eval(phase).items():
        ds=[];core=[]
        for s in rs:
            x,*_=v6.diagnostic(s.raw)
            choices=[t for t in train if relation_key(t.raw)==relation_key(s.raw)and t.template!=s.template]if kind=='known_relation_new_source'else train
            ys=[v6.diagnostic(t.raw)[0]for t in choices]
            ds.append(min(float(np.linalg.norm(x-y))for y in ys));core.append(min(float(np.linalg.norm(x[:kept]-y[:kept]))for y in ys))
        comp[kind]={'rows':len(rs),'mean_nearest_full_l2':float(np.mean(ds)),'mean_nearest_core_l2':float(np.mean(core)),'zero_core':sum(v==0 for v in core)}
    summary=v6.summary()
    return dict(seed=seed,phase=phase,diagnostic=diagnostic,common_gate=summary['common_gate'],local_gate=summary['local_gate'],
                sketch_bytes=summary['sketch_bytes'],global_sham_bytes=summary['global_sham_bytes'],
                held_source_geometry=heldresults,composition=comp,transport_status=dict(n),max_norm_error=max((x[0]for x in errors),default=0),
                max_angle_error=max((x[1]for x in errors),default=0),receipts=receipts)

def law_test(seed,law,method):
    # Source-only counterfactual positive: A/B parity reverses with literal context.
    rows=[s for s in inventory('A',full=True)if s.split in ('fit','cal')and (s.bits[4]^s.bits[5])==(0 if law=='global'else s.bits[2])]
    m=CrossedCandidateV5(CandidateConfig(enabled=True,allow_shared_fallback=True,seed=seed))if method=='original'else common_support(seed)
    windows=[]
    for i in (0,1):
        block=[s for s in rows if s.bits[6]==i]
        m.observe_window(block,i)
        windows.append(dict(window=i,sources=len(block),raw_hash=sha(canon(sorted(s.digest for s in block))),routes=chart_diagnose(m,i)))
    return dict(seed=seed,law=law,method=method,windows=windows,active_routes=m.summary()['chart']['active_routes'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    worlds=[]
    for seed in SEEDS:
        for phase in ('A','B'):
            x=structural(seed,phase);worlds.append(x)
            print(seed,phase,'common',x['common_gate']['qualified'],'local',x['local_gate']['qualified'],'status',x['transport_status'],
                  'held orientation', {k:round(v['orientation']['cosine_distance_mean'],4)for k,v in x['held_source_geometry'].items()},flush=True)
    laws=[]
    # Fresh independent seeds absent from V5 charts; 2 worlds deliberately global vs context-conditioned.
    for seed in (3681,3697):
        for law in ('global','contextual'):
            for method in ('original','repair'):
                l=law_test(seed,law,method);laws.append(l)
                print('law',seed,law,method,'active',l['active_routes'],flush=True)
    a.out.write_text(json.dumps({'scope':'source-only controlled grammar and synthetic 64D boundary; no native read, write or efficacy','worlds':worlds,'law_controls':laws},sort_keys=True,indent=2)+'\n')
