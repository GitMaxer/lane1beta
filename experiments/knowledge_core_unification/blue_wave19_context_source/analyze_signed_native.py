"""Summarize physical signed reserve readouts without treating forms as seeds."""
import argparse,json,collections
from pathlib import Path

def summarize(r):
    if r.get('status')!='complete':return dict(seed=r['seed'],status=r.get('status'),error=r.get('error'),completed_arms=list(r.get('arms',{})),training_ticks=r.get('train_ticks'))
    cases={x['key']:x for x in r['cases']};out={};reference=None;reference_rows=None;reference_transport=None
    for mode,a in r['arms'].items():
        rows={x['case_id']:x for x in a['post']['rows']}
        if set(rows)!=set(cases):raise ValueError('full native readout inventory')
        if reference is None:
            reference=rows
            # Use final selected CA3 row on exact TRAIN only as a diagnostic,
            # not a teacher or selection rule for evaluation.
            by_prompt={x['prompt']:x for x in a['transport']};reference_transport=by_prompt
            reference_rows=collections.defaultdict(list)
            for k,c in cases.items():
                if c['split'] in ('old_train','cal_train') and c['prompt'] in by_prompt:
                    reference_rows[by_prompt[c['prompt']]['selected_sha']].append(c['answer'])
        families=collections.defaultdict(list)
        for k,x in rows.items():families[x['family_id']].append(x)
        old=[k for k,x in rows.items() if x['family_id'].startswith('old_')]
        held=[k for k,x in rows.items() if x['family_id']=='held_context']
        groups=collections.defaultdict(list)
        for k in held:groups[tuple(cases[k]['visible'])].append(rows[k]['completed_correct'])
        old_surface=sum(reference[k]['surface_ids']==rows[k]['surface_ids'] and reference[k]['decision_ids']==rows[k]['decision_ids'] for k in old)
        old_receipts=sum(reference[k]['observed_receipt_sha256']==rows[k]['observed_receipt_sha256'] for k in old)
        x=dict(families={f:dict(total=len(v),content_eos=sum(int(y['completed_correct'])for y in v),content=sum(int(y['content_exact'])for y in v),eos=sum(int(y['learned_eos'])for y in v),eventless=sum(int(y['eventless_decisions']>0)for y in v))for f,v in families.items()},held_both_forms=sum(all(z)for z in groups.values()),held_groups=len(groups),old_surface_parity=old_surface,old_receipt_parity=old_receipts,old_total=len(old),ticks=a['post']['physical_ticks'],transport_calls=len(a['transport']))
        selected={v['prompt']:v for v in a['transport']}
        local=collections.defaultdict(collections.Counter)
        for k,rw in rows.items():
            c=cases[k];f=rw['family_id'];v=selected.get(c['prompt']);labels=reference_rows.get(v['selected_sha'],[]) if v else []
            local[f]['n']+=1;local[f]['unique_train_row']+=int(len(labels)==1);local[f]['matching_train_label']+=int(c['answer'] in labels);local[f]['completed_correct']+=int(rw['completed_correct'])
        x['ca3_row_diagnostic']={k:dict(v)for k,v in local.items()}
        if mode!='exact':
            pairs=[(reference_transport[cases[k]['prompt']],selected[cases[k]['prompt']]) for k in held]
            x.update(held_presented_changed=sum(a['presented_sha']!=b['presented_sha']for a,b in pairs),held_ca3_changed=sum(a['selected_sha']!=b['selected_sha']for a,b in pairs))
            x.update(held_corrected=sum(rows[k]['completed_correct']and not reference[k]['completed_correct']for k in held),held_lost=sum(reference[k]['completed_correct']and not rows[k]['completed_correct']for k in held),held_surface_changed=sum(rows[k]['surface_ids']!=reference[k]['surface_ids']for k in held))
        out[mode]=x
    # The four CAL-train cues must all be content+EOS; otherwise transfer has
    # no learned sign readout qualification. Controls are frozen read arms.
    cal=out['exact']['families']['cal_train'];held=out['exact']['held_both_forms']
    return dict(seed=r['seed'],status='complete',total_actual_ticks=r['total_actual_ticks'],training_ticks=r['train_ticks'],trained_pin=r['trained_pin'],all_cal_content_eos=(cal['content_eos']==cal['total']),strong_native_gate=(cal['content_eos']==cal['total'] and all(held>v['held_both_forms'] for mode,v in out.items()if mode!='exact') and all(v['old_surface_parity']==v['old_total'] for v in out.values())),arms=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('inputs',type=Path,nargs='+');p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps([summarize(json.loads(x.read_text()))for x in a.inputs],indent=2)+'\n')
