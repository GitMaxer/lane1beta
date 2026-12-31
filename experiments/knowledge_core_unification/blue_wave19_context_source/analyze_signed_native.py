"""Summarize physical signed reserve readouts without treating forms as seeds."""
import argparse,json,collections

ARMS=('exact','projected','novelty_constant','sign_swapped')
FAMILIES={'old_train':15,'old_form':15,'cal_train':4,'cal_form':4,'held_context':16}

def require(ok,message):
    if not ok:raise ValueError(message)

def _validate_post(post,cases,transport):
    n=len(cases);rows=post['rows']
    require(len(rows)==n and {x['case_id'] for x in rows}==set(cases) and post['case_count']==n,'full unique readout inventory')
    prompts={x['prompt'] for x in transport}
    require(len(prompts)==len(transport)==n and prompts=={c['prompt'] for c in cases.values()},'complete unique transport inventory')
    require(post['observed_rollout_receipts_verified'] is True and post['registered_vocab_count']==50257,'verified full-vocabulary receipts')
    for row in rows:
        c=cases[row['case_id']]
        require(row['family_id']==c['split'] and row['native_surface_verified'] is True,'exact family and native surface')
        content=row['observed_output'].strip()==c['answer'];eos=row['finish_reason']=='learned_eos'
        require(eos==(row['decision_ids'][-1:]==[50256]) and 50256 not in row['decision_ids'][:-1],'natural EOS decision parity')
        trace=row['raw_decisions'];require(bool(trace) and len(trace)==row['decision_count'] and all(type(d['eventful']) is bool for d in trace),'physical decision ledger')
        eventless=sum(not d['eventful'] for d in trace)
        require(eventless==row['eventless_decisions'] and all(d['vocabulary']==50257 and d['selected']==d['argmax'] for d in trace if d['eventful'] and d['selected'] is not None),'raw event/argmax parity')
        require([d['selected'] for d in trace if d['eventful'] and d['selected'] is not None]==row['decision_ids'] and row['surface_ids']==[t for t in row['decision_ids'] if t!=50256],'raw committed decisions/surface')
        require(row['content_exact'] is content and row['learned_eos'] is eos and row['completed_correct'] is (content and eos and not eventless),'raw content/natural EOS receipt disagreement')
        require(type(row['physical_ticks']) is int and row['physical_ticks']>=0,'physical row ticks')
    require(sum(x['physical_ticks'] for x in rows)==post['physical_ticks'] and sum(x['completed_correct'] for x in rows)==post['completed_correct'],'native aggregate parity')
    return post['physical_ticks']

def validate(r):
    require(r.get('candidate_only') is True,'candidate-only experiment ledger')
    cases={c['key']:c for c in r['cases']}
    require(len(cases)==len(r['cases'])==54 and len({c['prompt'] for c in cases.values()})==54 and collections.Counter(c['split'] for c in cases.values())==FAMILIES,'fixed unique native case inventory')
    total=r['train_ticks']+r['pre']['physical_ticks']
    if 'gate' in r:
        gate=r['gate'];gp=gate['post'];wanted={k:c for k,c in cases.items()if c['split']in ('old_train','cal_train')}
        total+=_validate_post(gp,wanted,gate['transport'])
        require(gate['qualified'] is all(q['completed_correct']for q in gp['rows'] if q['family_id']=='cal_train'),'CAL gate qualification')
    # A separately completed CAL-only refusal is valid evidence, not a held pass.
    if not r['arms'] and 'gate' in r:
        require(r['gate']['qualified'] is False or r.get('gate_only') is True,'missing frozen arms for qualified gate')
    else:
        require(set(r['arms'])==set(ARMS),'all four native arms mandatory')
        for mode in ARMS:
            a=r['arms'][mode];total+=_validate_post(a['post'],cases,a['transport'])
    require(total==r['total_actual_ticks'],'actual total physical ticks')
    return cases

def summarize(r):
    if r.get('status')!='complete':return dict(seed=r['seed'],status=r.get('status'),error=r.get('error'),completed_arms=list(r.get('arms',{})),training_ticks=r.get('train_ticks'))
    cases=validate(r);out={};reference=None;reference_rows=None;reference_transport=None
    if not r['arms']:
        return dict(seed=r['seed'],status='gate_only_complete',total_actual_ticks=r['total_actual_ticks'],training_ticks=r['train_ticks'],trained_pin=r['trained_pin'],all_cal_content_eos=r['gate']['qualified'],strong_native_gate=False,arms={})
    # The exact arm is always the reference, irrespective of JSON insertion order.
    for mode in ARMS:
        a=r['arms'][mode]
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
            if 'gate' in r:
                pairs=[(reference_transport[cases[k]['prompt']],selected[cases[k]['prompt']]) for k in held]
                x.update(held_presented_changed=sum(a['presented_sha']!=b['presented_sha']for a,b in pairs),held_ca3_changed=sum(a['selected_sha']!=b['selected_sha']for a,b in pairs))
            x.update(held_corrected=sum(rows[k]['completed_correct']and not reference[k]['completed_correct']for k in held),held_lost=sum(reference[k]['completed_correct']and not rows[k]['completed_correct']for k in held),held_surface_changed=sum(rows[k]['surface_ids']!=reference[k]['surface_ids']for k in held))
        out[mode]=x
    # The four CAL-train cues must all be content+EOS; otherwise transfer has
    # no learned sign readout qualification. Controls are frozen read arms.
    cal=out['exact']['families']['cal_train'];held=out['exact']['held_both_forms']
    return dict(seed=r['seed'],status='complete',total_actual_ticks=r['total_actual_ticks'],training_ticks=r['train_ticks'],trained_pin=r['trained_pin'],all_cal_content_eos=(cal['content_eos']==cal['total']),strong_native_gate=(cal['content_eos']==cal['total'] and all(held>v['held_both_forms'] for mode,v in out.items()if mode!='exact') and all(v['old_surface_parity']==v['old_total'] and v['old_receipt_parity']==v['old_total'] for v in out.values())),arms=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('inputs',type=Path,nargs='+');p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps([summarize(json.loads(x.read_text()))for x in a.inputs],indent=2)+'\n')
