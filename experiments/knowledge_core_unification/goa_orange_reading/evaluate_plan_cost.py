"""R19 workload-grid cost/regret evaluation and independent CAL gate."""
from __future__ import annotations
import argparse,hashlib,json,math,statistics,time
from pathlib import Path
import numpy as np
from .benchmark_plan_cost import POLICY_SHA,load_policy
from .plan_cost_selector import (ARMS,POLICIES,Workload,estimated_feasible,memory_estimate,simple_choice,fixed_choice,should_profile,recommend)

def memory_caps(n,D):return (65536+256*n,65536+1200*n,65536+10*n*D,65536+24*n*D)

def actual_cost(panel,key,mode,w,selection_ms=0.,profile=False):
    if mode is None:return None
    a=panel['arms'][mode];r=a['regimes'][key];p=panel['profile'];q=r['exact']
    if q<1:raise ValueError('empty measured regime')
    peak=max(a['setup_peak_bytes'],a['retained_bytes']+r['query_peak_bytes'],p['peak_bytes']if profile else 0)
    cost=a['setup_cpu_ms']+w.reads*r['mean_query_cpu_ms']+selection_ms+(p['cpu_ms']if profile else 0.)
    # Expected aggregate logical traffic for declared N, extrapolated from
    # actual fixed measured workload queries. Separate source/local/hash.
    factor=w.reads/q
    traffic=dict(source_setup=a['setup_source_bytes'],profile_source=p['source_bytes']if profile else 0,source_score=factor*r['source_payload'],
                 source_hash=factor*r['source_hash'],qualifier_hash=factor*r['qualifier_hash'],local=factor*r['local'],promotion=factor*r['promotion'],
                 query_gather=factor*r['query_gather'],query_projection=factor*r['query_projection'],pair_gather=factor*r['pair_gather'],
                 basis_reads=factor*r['basis_reads'],query_indices=factor*r['query_indices'],query_interactions=factor*r['query_interactions'],
                 authority_censuses=a['setup_authority_calls']+(p['authority_calls']if profile else 0)+factor*(r['score_authority']+r['qualifier_authority']))
    return dict(mode=mode,feasible=peak<=w.memory_cap,observed_peak_bytes=peak,cpu_ms=cost,setup_cpu_ms=a['setup_cpu_ms'],query_cpu_ms=w.reads*r['mean_query_cpu_ms'],
                profile_cpu_ms=p['cpu_ms']if profile else 0.,selection_cpu_ms=selection_ms,traffic=traffic)

def evaluate_workloads(panels,model):
    rows=[]
    for panel in panels:
        n,D=panel['pages'],panel['width']
        for key,reg in panel['regimes'].items():
            for N in (1,4,16,64,256):
                for capi,cap in enumerate(memory_caps(n,D)):
                    w=Workload(n,D,reg['selected_fraction'],reg['runs'],reg['threshold'],N,cap)
                    oracle_choices=[actual_cost(panel,key,m,w)for m in ARMS];ok=[x for x in oracle_choices if x['feasible']];oracle=min(ok,key=lambda x:(x['cpu_ms'],ARMS.index(x['mode'])))if ok else None
                    est=set(estimated_feasible(model,w));actual={x['mode']for x in ok}
                    choices={}
                    for policy in POLICIES:
                        st=time.process_time_ns();feasible=estimated_feasible(model,w);pred=None;profile=False
                        if policy=='simple':mode=simple_choice(feasible,w)
                        elif policy.startswith('fixed_'):mode=fixed_choice(policy,feasible)
                        else:
                            use_profile=policy=='model_profile';pred=recommend(model,w,panel['profile']if use_profile else None,use_profile=use_profile)
                            mode=pred['choice'];profile=bool(pred['profile_requested']) and use_profile
                        selection=(time.process_time_ns()-st)/1e6
                        x=actual_cost(panel,key,mode,w,selection_ms=selection,profile=profile)
                        # If the profile was requested despite an optimistic
                        # memory estimate, charge it and expose invalid cap,
                        # even when its features were not accepted.
                        if x is None:
                            x=dict(mode=None,feasible=False,observed_peak_bytes=panel['profile']['peak_bytes']if profile else 0,cpu_ms=selection+(panel['profile']['cpu_ms']if profile else 0.),setup_cpu_ms=0.,query_cpu_ms=0.,profile_cpu_ms=panel['profile']['cpu_ms']if profile else 0.,selection_cpu_ms=selection,traffic={})
                        x['profile_invoked']=profile;x['profile_source_bytes']=panel['profile']['source_bytes'] if profile else 0;x['profile_authority_calls']=panel['profile']['authority_calls'] if profile else 0;x['estimated_peak_bytes']=memory_estimate(model,mode,w)if mode else None
                        x['regret']=x['cpu_ms']/oracle['cpu_ms']-1 if oracle and x['feasible']else None
                        x['choice_error']=bool(oracle and x['feasible']and mode!=oracle['mode']);x['cap_miss']=bool(mode is not None and not x['feasible'])or bool(profile and panel['profile']['peak_bytes']>cap)
                        if pred is not None:
                            x['switched']=pred.get('switched',False);x['supported']=pred.get('supported',False);x['candidate']=pred.get('candidate');x['reason']=pred['reason'];x['predicted_nominal_gain']=pred.get('predicted_nominal_gain')
                            estimate=pred.get('predictions',{}).get(mode)
                            if estimate and x['feasible']:
                                actual_without_overhead=x['setup_cpu_ms']+x['query_cpu_ms'];x['prediction_abs_rel_error']=abs(estimate[0]-actual_without_overhead)/max(actual_without_overhead,1e-12)
                        choices[policy]=x
                    rows.append(dict(panel=panel['label'],phase=panel['phase'],regime=key,pages=n,width=D,selected_fraction=w.selected_fraction,runs=w.runs,threshold=w.threshold,reads=N,cap=cap,cap_index=capi,oracle=oracle,estimated_feasible=sorted(est),actual_measured_feasible=sorted(actual),memory_false_feasible=sorted(est-actual),memory_conservatively_excluded=sorted(actual-est),choices=choices))
    return rows

def summarize(rows):
    oracle_rows=[r for r in rows if r['oracle'] is not None]
    common=[r for r in oracle_rows if all(r['choices'][p]['feasible']for p in POLICIES)]
    out={}
    for p in POLICIES:
        valid=[r['choices'][p]for r in oracle_rows if r['choices'][p]['feasible']];allx=[r['choices'][p]for r in oracle_rows];reg=[x['regret']for x in valid];traffic={}
        for x in valid:
            for k,v in x['traffic'].items():traffic[k]=traffic.get(k,0)+v
        z=dict(valid=len(valid),abstained=sum(x['mode']is None for x in allx),cap_misses=sum(x['cap_miss']for x in allx),coverage=len(valid)/len(oracle_rows)if oracle_rows else 0,
               choices_wrong=sum(x['choice_error']for x in valid),profile_invocations=sum(x['profile_invoked']for x in allx),switches=sum(x.get('switched',False)for x in allx),
               total_cpu_common_ms=sum(r['choices'][p]['cpu_ms']for r in common),total_valid_cpu_ms=sum(x['cpu_ms']for x in valid),total_profile_cpu_ms=sum(x['profile_cpu_ms']for x in allx),total_profile_source_bytes=sum(x['profile_source_bytes']for x in allx),total_profile_authority_calls=sum(x['profile_authority_calls']for x in allx),total_selection_cpu_ms=sum(x['selection_cpu_ms']for x in allx),
               mean_regret=float(np.mean(reg))if reg else None,median_regret=float(np.median(reg))if reg else None,p90_regret=float(np.quantile(reg,.9))if reg else None,max_regret=max(reg)if reg else None,
               mean_regret_common=float(np.mean([r['choices'][p]['regret']for r in common]))if common else None,traffic_valid_expected=traffic,
               choices={m:sum(x['mode']==m for x in allx)for m in ARMS})
        errs=[x['prediction_abs_rel_error']for x in valid if 'prediction_abs_rel_error'in x]
        if errs:z['median_prediction_abs_rel_error']=float(np.median(errs));z['p90_prediction_abs_rel_error']=float(np.quantile(errs,.9))
        out[p]=z
    return dict(workloads=len(rows),oracle_feasible=len(oracle_rows),common_covered=len(common),memory_false_feasible_arm_workloads=sum(len(r['memory_false_feasible'])for r in rows),memory_conservatively_excluded_arm_workloads=sum(len(r['memory_conservatively_excluded'])for r in rows),oracle_cpu_common_ms=sum(r['oracle']['cpu_ms']for r in common),policies=out)

def cal_gate(summary):
    p=summary['policies'];model=p['model_profile'];simple=p['simple'];fixed=min((p[k]['total_cpu_common_ms'],k)for k in ('fixed_direct','fixed_full','fixed_hybrid','fixed_energy'))
    checks=dict(common_nonempty=summary['common_covered']>0,zero_cap_misses=model['cap_misses']==0,coverage_not_worse=model['coverage']>=simple['coverage'],
                gain_vs_simple=model['total_cpu_common_ms']<=.98*simple['total_cpu_common_ms'] if summary['common_covered'] else False,
                gain_vs_best_fixed=model['total_cpu_common_ms']<=.98*fixed[0] if summary['common_covered'] else False,
                regret_not_worse=model['mean_regret_common']<=simple['mean_regret_common'] if summary['common_covered'] else False)
    return dict(enabled=all(checks.values()),checks=checks,best_fixed=fixed[1],mode='guarded advisory' if all(checks.values()) else 'advisory/abstain only; explicit simple policy retained')

def main():
    p=argparse.ArgumentParser();p.add_argument('--measurements',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--frozen-gate',type=Path);p.add_argument('--summary',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);a=p.parse_args()
    load_policy();v=json.loads(a.measurements.read_text());m=json.loads(a.model.read_text());model_sha=hashlib.sha256(a.model.read_bytes()).hexdigest()
    if v['policy_sha']!=POLICY_SHA or m['policy_sha']!=POLICY_SHA or m['fit_phase']!='dev' or v.get('frozen_model_sha')!=model_sha:raise ValueError('frozen cost provenance mismatch')
    rows=evaluate_workloads(v['panels'],m['model']);summ=summarize(rows)
    per_panel={p['label']:summarize([r for r in rows if r['panel']==p['label']])for p in v['panels']}
    result=dict(policy_sha=POLICY_SHA,model_sha=model_sha,measurement_sha=hashlib.sha256(a.measurements.read_bytes()).hexdigest(),phase=v['phase'],summary=summ,per_panel=per_panel)
    if v['phase']=='cal':result['gate']=cal_gate(summ)
    else:
        if not a.frozen_gate:raise ValueError('HELD evaluation requires frozen CAL gate')
        gate=json.loads(a.frozen_gate.read_text());gate_sha=hashlib.sha256(a.frozen_gate.read_bytes()).hexdigest()
        if gate['policy_sha']!=POLICY_SHA or gate['model_sha']!=model_sha or v.get('frozen_gate_sha')!=gate_sha:raise ValueError('CAL decision changed')
        result['frozen_gate']=gate['gate'];result['frozen_gate_sha']=gate_sha;result['held_model_choices']='hypothetical advisory evaluation; no auto runtime'
    a.summary.write_text(json.dumps(result,indent=2)+'\n');a.raw.write_text(json.dumps(rows,indent=2)+'\n')

if __name__=='__main__':main()
