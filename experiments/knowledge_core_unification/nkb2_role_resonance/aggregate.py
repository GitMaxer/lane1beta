"""Public aggregate only; no source strings, neurons, token IDs or raw traces."""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np

def smoke(d):
    rows={}
    for r in d['reads']:
        ws=r['windows'];ds=[(w,x) for w in ws for x in w['deliveries'] if x['dose']>0]
        roles='role_CB' in r['mode']
        exact=0
        if roles:
            for w,x in ds:
                assert any(x['record']==p['record'] and x['kind']==p['role'] and x['zone']==p['zone']
                           and x['geometry']==p['geometry'] for p in w['resonances'])
                exact+=1
        rows[r['mode']]=dict(ticks=r['ticks'],elapsed_seconds=r['elapsed_seconds'],doses=len(ds),
            direct_page_doses=sum(x['record'].startswith('fact-') for _,x in ds),source_fallback_doses=sum(x['record']=='source' for _,x in ds),
            exact_role_doses=exact,operator_calls=sum(w['operator_calls'] for w in ws),deferred=sum(len(w.get('deferred',[])) for w in ws),
            undelivered=sum(len(w.get('undelivered',[])) for w in ws),roles_delivered=sorted(set(x['kind'] for _,x in ds)),
            dendritic_rows=sum(len(w.get('dendritic',[])) for w in ws),score_parity=r['score_parity'],
            total_dose=sum(x['dose'] for _,x in ds))
    # Separate exploratory same-parent page-composition differences; these
    # are not the strict dose-matched source-only causal panel.
    comp=dict(paired=0,base_equal=0,dose_matched=0,role_matched=0,geometry_distinct=0,
              branch_distinct=[0]*7,branch_voltage_distinct=[0]*7,soma_distinct=0,spikes_distinct=0,mesh_distinct=0)
    a=next((r for r in d['reads'] if r['mode']=='role_CB'),None)
    b=next((r for r in d['reads'] if r['mode']=='mixed_role_CB'),None)
    if a and b:
        for x,y in zip(a['windows'],b['windows']):
            if x['position']!=y['position'] or x['ca3']!=y['ca3'] or x['start']!=y['start']:continue
            peer={(r['tick'],r['zone']):r for r in y['deliveries']}
            dx={(r['tick'],r['zone']):r for r in x['dendritic']};dy={(r['tick'],r['zone']):r for r in y['dendritic']}
            for r in x['deliveries']:
                k=(r['tick'],r['zone']);q=peer.get(k)
                if q is None or k not in dx or k not in dy or r['dose']<=0 or q['dose']<=0:continue
                comp['paired']+=1;comp['base_equal']+=r['base']==q['base'];comp['role_matched']+=r['kind']==q['kind']
                comp['geometry_distinct']+=r['geometry']!=q['geometry'];comp['dose_matched']+=abs(r['dose']-q['dose'])<=1e-7*max(1.,r['dose'])
                e,f=dx[k],dy[k]
                for kind,field in [('branch_distinct','branches'),('branch_voltage_distinct','branch_v')]:
                    delta=np.linalg.norm((np.asarray(e[field])-np.asarray(f[field])).reshape(-1,7),axis=0)
                    comp[kind]=[int(t)+int(v>1e-10) for t,v in zip(comp[kind],delta)]
                comp['soma_distinct']+=bool(np.linalg.norm(np.asarray(e['vs'])-np.asarray(f['vs']))>1e-10)
                comp['spikes_distinct']+=e['spikes']!=f['spikes']
            frames={f['tick']:f for f in y['frames']}
            comp['mesh_distinct']+=sum(f['mesh']!=frames[f['tick']]['mesh'] for f in x['frames'] if f['tick'] in frames)
    return dict(status=d['status'],ticks=d['physical_ticks'],acquired=sum(x['status']=='acquired' for x in d['training']),
                memory_unchanged=d.get('bank_before')==d.get('bank_after'),modes=rows,composition_differential=comp)


def panel(d):
    rows={}
    for mode in d['planned_modes']:
        rr=[r for r in d['attempts'] if r['mode']==mode and 'result' in r]
        rows[mode]=dict(attempts=len(rr),complete=sum(r['completed'] for r in rr),
                        first_correct=sum(r['sequence'][0]['prefix']>=1 for r in rr),
                        two_token_prefix=sum(r['sequence'][0]['prefix']>=2 for r in rr),
                        native_eos=sum(bool(r['result']['report']['rows'][0]['learned_eos']) for r in rr),ticks=sum(r['ticks'] for r in rr),
                        nonzero_doses=sum(x['dose']>0 for r in rr for w in r['windows'] for x in w['deliveries']),
                        native_event_rows=sum(x['native_eventful'] for r in rr for x in r['result']['rows']),
                        rollback_exact=sum(r.get('rollback_exact',False) for r in rr),
                        elapsed_seconds=sum(r['elapsed_seconds'] for r in rr),cpu_seconds=sum(r.get('cpu_seconds',0.) for r in rr),
                        external_chart_receipts=sum(r.get('chart_receipt_delta',0) for r in rr))
    def contrast(rr):
        return dict(matched=len(rr),changed_role_rows=sum(r['source_contrast']>1e-10 for r in rr),
                    invariant_role_rows=sum(r['source_contrast']<=1e-10 for r in rr),
                    changed_role_afferent_distinct=sum(r['source_contrast']>1e-10 and r['afferent_distinct'] for r in rr),
                    afferent_distinct=sum(r['afferent_distinct'] for r in rr),
                    branch_distinct=[sum(r['branches'][i]>1e-10 for r in rr) for i in range(7)],
                    branch_voltage_distinct=[sum(r['branch_voltage'][i]>1e-10 for r in rr) for i in range(7)],
                    soma_distinct=sum(r['soma']>1e-10 for r in rr),spikes_distinct=sum(r['spikes_distinct'] for r in rr),
                    mesh_distinct=sum(r['mesh_distinct'] is True for r in rr),mesh_source_distinct=sum(r['mesh_source_distinct'] is True for r in rr))
    # Count SLL differences only on the common causal prefix of paired arms.
    rr=d['attempts'];pair_count=0;paired_rows=0;different=0;score_different=0;ca3_equal=0;ca3_pairs=0;phase_lane_pairs=0;phase_lane_changes=0
    for c in sorted({r['case_id'] for r in rr}):
        a=next((r for r in rr if r['case_id']==c and r['mode']=='role_CB' and 'result' in r),None)
        b=next((r for r in rr if r['case_id']==c and r['mode']=='swap_role' and 'result' in r),None)
        if not a or not b:continue
        pair_count+=1
        for x,y in zip(a['result']['rows'],b['result']['rows']):
            if x['position']!=y['position']:break
            paired_rows+=1;different+=x['x']['sha']!=y['x']['sha'];score_different+=x['scores_sha']!=y['scores_sha']
            if x['selected']!=y['selected']:break
        pa={x['position']:x['selected'] for x in a['result']['rows']};pb={x['position']:x['selected'] for x in b['result']['rows']}
        for x,y in zip(a['windows'],b['windows']):
            if x['position']!=y['position'] or any(i not in pa or i not in pb or pa[i]!=pb[i] for i in range(x['position'])):break
            ca3_pairs+=1;ca3_equal+=x['ca3']==y['ca3']
        ph=next((r for r in rr if r['case_id']==c and r['mode']=='phase_role' and 'result' in r),None)
        if ph:
            for x,y in zip(a['windows'],ph['windows']):
                if x['position']!=y['position'] or x['ca3']!=y['ca3'] or not y.get('phase_calibrated'):continue
                q={(r['tick'],r['zone']):r for r in y['deliveries']}
                for r in x['deliveries']:
                    z=q.get((r['tick'],r['zone']))
                    if z and r['dose']>0 and z['dose']>0:phase_lane_pairs+=1;phase_lane_changes+=r['kind']!=z['kind']
    fit=d.get('phase_fit',{})
    return dict(status=d['status'],qualified=d.get('qualification',{}).get('completed',False),
                qualified_cases=len(d.get('qualification',{}).get('cases',[])),
                rebuild_training_ticks=d.get('rebuild_training_ticks',0),requalification_ticks=d.get('requalification_ticks',0),
                panel_ticks=d['physical_ticks'],fit_ticks=sum(r['ticks'] for r in d['fit_attempts']),fit_attempts=len(d['fit_attempts']),
                phase_ranks=fit.get('ranks',[]),phase_schedule_changed=fit.get('actual_schedule_change',False),phase_evidence=fit.get('evidence',[]),
                fit_contrast=contrast(fit.get('matched',[])),held_contrast=contrast(d.get('held_contrasts',[])),
                held_pairs=pair_count,paired_decoder_rows=paired_rows,distinct_decoder_rows=different,distinct_score_rows=score_different,
                ca3_pairs=ca3_pairs,ca3_equal=ca3_equal,phase_lane_pairs=phase_lane_pairs,phase_lane_changes=phase_lane_changes,bank_unchanged=d.get('bank_initial')==d.get('bank_final') and 'bank_final' in d,
                roles=rows,gram_residual=d.get('gram_residual'))


def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    res={'base':'cb88132cf4f1c679a95855fa80796c53ec6f01e1','seeds':{}}
    for seed in (28461,28463):
        item={}
        for name,fn in [('smoke',smoke),('receiver',panel)]:
            f=a.directory/f'{seed}-{name}.json'
            if f.exists():item[name]=fn(json.loads(f.read_text()))
        baseline=a.directory/f'{seed}.json'
        if baseline.exists():
            b=json.loads(baseline.read_text());item['fresh_qualification']=dict(status=b['status'],ticks=b['physical_ticks'],speech_attempts=b['speech_attempts'])
        for suffix in ('rebuild-refused','restore-refused'):
            f=a.directory/f'{seed}-{suffix}.json'
            if f.exists():
                b=json.loads(f.read_text());item[suffix]=dict(status=b['status'],ticks=b.get('rebuild_training_ticks',0)+b.get('requalification_ticks',0)+b.get('physical_ticks',0))
        res['seeds'][str(seed)]=item
    a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
