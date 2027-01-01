"""Fixed held-family candidate gate for P76; no learned labels or selection by held."""
import argparse,hashlib,json,statistics
from pathlib import Path
FACTORS=('role','reverse','context','attribute')
STAGES=('raw','cascade','branch_v','plateau','drive','linear_sum','soma')
ABLATIONS=('cascade_no_mix','no_plateau_drive','no_Mg_drive','center_basal','soma_linear_clamp')
def permit(candidate,baseline,random):
    """Both semantic contrasts improve; nuisance does not; surpass random gaps."""
    c,b,r=(q['stages']['soma']for q in (candidate,baseline,random))
    out={}
    for fam in ('development','held'):
        x,y,z=({k:p[fam][k]['relative_mean']for k in FACTORS}for p in (c,b,r))
        out[fam]=all(x[f]>y[f] and x[f]-x['context']>z[f]-z['context'] for f in ('role','reverse')) and x['context']<=y['context'] and candidate['soma_saturated']<=baseline['soma_saturated']
    return out
def summarize(raw):
    a=json.loads(raw.read_text());r={(q['seed'],q['layout'],q['regime'],q['mode']):q for q in a['runs']};S=sorted({q['seed']for q in a['runs']})
    def require(ok,msg):
        if not ok:raise ValueError(msg)
    require(len(r)==324 and a['P71_reference_snapshot_hash_matches']==72 and a['intervention_scope_checks']==294,'complete fixed component grid')
    stages={}
    for layout in ('stock_typed','typed','deranged'):
        v=[r[i,layout,'primary','stock']['snapshots']['32']for i in S]
        stages[layout]={stage:{fam:{f:statistics.mean(q['stages'][stage][fam][f]['relative_mean']for q in v)for f in FACTORS}for fam in ('development','held')}for stage in STAGES}
    cells=[]
    for reg in ('primary','stress'):
        modes=sorted({q['mode']for q in a['runs']if q['regime']==reg})
        for mode in modes:
            for t in (4,32):
                z=[r[i,'typed',reg,mode]['snapshots'][str(t)]for i in S]
                q={fam:{f:dict(relative_mean=statistics.mean(p['stages']['soma'][fam][f]['relative_mean']for p in z),
                                           L2_mean=statistics.mean(p['stages']['soma'][fam][f]['L2_mean']for p in z))for f in FACTORS}for fam in ('development','held')}
                cells.append(dict(regime=reg,mode=mode,tick=t,plateau=statistics.mean(p['plateau_fraction'] for p in z),
                    saturated=statistics.mean(p['soma_saturated'] for p in z),soma_mean=statistics.mean(p['mean_soma']for p in z),soma=q))
    gate={}
    for mode in ABLATIONS:
        # Fixed selection criterion: both ticks, both source families (no fitting), ≥4/6 seeds each.
        passes={fam:0 for fam in ('development','held')}
        for seed in S:
            ticks=[permit(r[seed,'typed','primary',mode]['snapshots'][str(t)],r[seed,'typed','primary','stock']['snapshots'][str(t)],r[seed,'stock_typed','primary','stock']['snapshots'][str(t)])for t in (4,32)]
            for fam in passes:passes[fam]+=all(v[fam]for v in ticks)
        gate[mode]=dict(seeds_both_ticks=passes,pass_component_proxy=all(v>=4 for v in passes.values()),eligible_live=False)
    return dict(raw_result_sha=hashlib.sha256(raw.read_bytes()).hexdigest(),runs=len(r),actual_batch_step_calls=(len(r)+6)*32,
        P71_reference_snapshot_hash_matches=72,intervention_scope_checks=294,stock_stage_trajectory=stages,typed_ablation_cells=cells,candidate_gate=gate,
        candidate_criterion='Both role/reversal relative soma distances improve vs typed baseline; wrapper/context does not increase; both selective gaps vs random stock reference improve; saturation does not increase; both tick4/32, separately >=4/6 seeds development and held. No actual live eligibility from component ablation.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    a.out.write_text(json.dumps(summarize(a.raw),indent=2,allow_nan=False)+'\n')
