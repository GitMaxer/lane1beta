"""Compact transparent actual-native accounting, evidence and calibration."""
import collections,hashlib,json,statistics,math
from pathlib import Path
from metrics import panel,compact_arm,calibrate,auc,rates,strict_threshold
from receipt import classify
D=Path(__file__).parent;PIN='4aa429014f4a06ddc96b5140081389e98d477b6b';DIGEST='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71';KEYS=('physical_ticks','training_ticks','sll','verified_owners','public_calls','teacher_calls')
R={};account={};tot=collections.Counter();paths=[]
for p in sorted(D.glob('*.json')):
    x=json.loads(p.read_text());r=x.get('result',{})
    if not all(k in r for k in KEYS):continue
    assert x['source']==PIN and x['runtime_source_sha256']==DIGEST
    R[p.stem]=r;account[p.name]={k:r[k] for k in KEYS};tot.update(account[p.name]);paths.append(p)
assert len(R)==16 and tot['physical_ticks']==25157 and tot['sll']==1071 and tot['verified_owners']==128

def compact(q):
    return dict(i=q['i'],kind=q['kind'],context_kind=q['context_kind'],arm=q['arm'],chemical=q['chemical'],son_mode=q['son_mode'],extra_windows=q['extra_windows'],actual=q['decoder'],expected=q.get('expected'),produced_bytes_hex=q['produced_bytes_hex'],expected_bytes_hex=q['expected_bytes_hex'],complete=q['byte_complete'],lease=q['lease_owner'],expected_owner=q['expected_owner'],ticks=q['ticks'],finish=q['epistemic']['generation_finish_reason'],ca3_resonance=q['epistemic']['ca3_top1_resonance'],epistemic_uncertainty=q['epistemic']['epistemic_uncertainty'])
def summary_arms(r):
    g=collections.defaultdict(list)
    for q in r['queries']:g[(q['arm'],q['chemical'],q['son_mode'],q['extra_windows'],q.get('feedback','stock'))].append(q)
    return [dict(arm=k[0],chem=k[1],son=k[2],extra=k[3],feedback=k[4],**compact_arm(qs)) for k,qs in g.items()]
def paired(r,compare='chemical'):
    g=collections.defaultdict(list)
    for q in r['queries']:g[q['i']].append(q)
    out=collections.defaultdict(collections.Counter)
    for qs in g.values():
        base=next(q for q in qs if q['arm']=='position_lease' and q['chemical']=='stock' and q['son_mode']=='stock' and q['extra_windows']==0 and q.get('feedback','stock')=='stock')
        aa=[x for x in base['events'] if x['phase']=='source'];am=[x for x in base['events'] if x['phase']=='decoder']
        for q in qs:
            if q is base or q['arm']!='position_lease':continue
            k=(q['chemical'],q['son_mode'],q['extra_windows'],q.get('feedback','stock'));m=out[k];m['n']+=1;m['output_changed']+=q['decoder']!=base['decoder'];m['owner_changed']+=q['lease_owner']!=base['lease_owner'];m['full_logit_changed']+=[x['full_logit_sha'] for x in q['distributions']]!=[x['full_logit_sha'] for x in base['distributions']]
            bb=[x for x in q['events'] if x['phase']=='source'];bm=[x for x in q['events'] if x['phase']=='decoder'];m['source_frames']+=len(aa);assert len(aa)==len(bb)
            for field in ('input','ec','dg','ca3','context','mesh'):
                m['source_'+field+'_different']+=sum(x[field]!=y[field] for x,y in zip(aa,bb))
            m['source_query_different']+=q['prep_stats'][-1]['query']!=base['prep_stats'][-1]['query']
            for field in ('ach','ne','da','da_phasic'):
                m['motor_'+field+'_different']+=sum(abs(x['consumed'][field]-y['consumed'][field])>1e-8 for x,y in zip(am,bm))
            m['motor_matched_ticks']+=min(len(am),len(bm))
    return [dict(chem=k[0],son=k[1],extra=k[2],feedback=k[3],**v) for k,v in out.items()]

P={s:panel(R[f'epistemic_{s}']) for s in (193,194)};A={s:[q for q in p if q['kind']!='lexical' and q['arm']=='position_lease' and q['chemical']=='stock' and q['son_mode']=='stock'] for s,p in P.items()}
public=panel(R['public_180']);public_base=[x for x in public if x['kind']!='lexical' and x['arm']=='position_lease' and x['chemical']=='stock'];all_base=A[193]+A[194]+public_base
source_status=collections.Counter(q['receipt']['source']['status'] for q in all_base)
positions=[p for q in all_base for p in q['receipt']['positions']]
meta=[];meta_live=[];action=[];feedback=[];residual=[];thermo=[];ex=[]
for seed in (193,194):
    r=R[f'meta_flag_{seed}'];m=[x for x in r['captured_training_frames'] if x['measurement_available']];test=[z['meta_phys'] for q in r['queries'] for z in q['events']];sc=[]
    for q in r['queries']:
        sc.append(dict(kind=q['kind'],i=q['i'],native=[z for z in q['shadow_stock'] if z['phase']=='source'][-1]['confidence'],normalized=[z for z in q['shadow_normalized'] if z['phase']=='source'][-1]['confidence']))
    meta.append(dict(seed=seed,scale=r['scale'],persistent_frames=len(r['captured_training_frames']),measured_frames=len(m),measured_clipped_1=sum(x['clipped']==1 for x in m),missing_frames=len(r['captured_training_frames'])-len(m),measured_raw_min=min(x['raw_total'] for x in m),measured_raw_max=max(x['raw_total'] for x in m),query_frames=len(test),query_measured=sum(z['measurement_available'] for z in test),query_raw_zero=sum(z['raw_total']==0 for z in test),native_exact_replay=r['actual_final_meta']==r['stock_replay']['final'],confidence_rows=sc,source_normalized_auc=auc([x['normalized'] for x in sc if x['kind']=='known'],[x['normalized'] for x in sc if x['kind']=='negative']),source_native_auc=auc([x['native'] for x in sc if x['kind']=='known'],[x['native'] for x in sc if x['kind']=='negative'])))
    r=R[f'meta_live_{seed}'];g=collections.defaultdict(list)
    for q in r['queries']:g[q['i']].append(q)
    meta_live.append(dict(seed=seed,readout_restored=r['actual_meta_restored']=={k:r['actual_final_meta'][k] for k in ('w_out','b_out')},pairs=[dict(i=a['i'],kind=a['kind'],same_decoder=a['decoder']==b['decoder'],same_logits=[z['full_logit_sha'] for z in a['distributions']]==[z['full_logit_sha'] for z in b['distributions']],stock_complete=a['byte_complete'],normalized_complete=b['byte_complete'],stock_confidence=[x['confidence'] for x in a['events'] if x['phase']=='source'],normalized_confidence=[x['confidence'] for x in b['events'] if x['phase']=='source'],stock_eligible=a['action_probe']['eligible'],normalized_eligible=b['action_probe']['eligible'],stock_status=a['action_probe']['outcome']['selection_status'],normalized_status=b['action_probe']['outcome']['selection_status'],stock_ticks=a['action_probe']['ticks'],normalized_ticks=b['action_probe']['ticks']) for a,b in g.values()]))
    r=R[f'action_{seed}'];g=collections.defaultdict(list)
    for q in r['queries']:g[q['i']].append(q)
    action.append(dict(seed=seed,arms={mode:dict(n=sum(q['action_probe']['mode']==mode for q in r['queries']),eligible=sum(q['action_probe']['eligible'] for q in r['queries'] if q['action_probe']['mode']==mode),committed=sum(q['action_probe']['outcome']['committed'] for q in r['queries'] if q['action_probe']['mode']==mode),physical_ticks=sum(q['action_probe']['ticks'] for q in r['queries'] if q['action_probe']['mode']==mode)) for mode in ('typed','untyped')},pairs=[dict(i=a['i'],kind=a['kind'],same_decoder=a['decoder']==b['decoder'],typed_eligible=a['action_probe']['eligible'],untyped_eligible=b['action_probe']['eligible'],typed_result=a['action_probe']['outcome']['selection_status'],untyped_result=b['action_probe']['outcome']['selection_status'],typed_ticks=a['action_probe']['ticks'],untyped_ticks=b['action_probe']['ticks']) for a,b in g.values()]))
    for filename,out in [(f'feedback_{seed}',feedback),(f'residual_{seed}',residual)]:
        r=R[filename];groups=collections.defaultdict(list)
        for q in r['queries']:groups[q['feedback']].append(q)
        item=dict(seed=seed,arms=[])
        for mode,qs in groups.items():
            rows=[z for q in qs for z in q['feedback_rows']];selected=[x for x in rows if x['novelty_before']!=x['novelty_after'] or x['attention_before']!=x['attention_after']];item['arms'].append(dict(mode=mode,**compact_arm(qs),changed_control_ticks=len(selected),novelty_changed=sum(x['novelty_before']!=x['novelty_after'] for x in selected),attention_changed=sum(x['attention_before']!=x['attention_after'] for x in selected),novelty_max=max(x['novelty_after'] for x in rows),attention_max=max(x['attention_after'] for x in rows)))
        item['paired']=paired(r)
        if filename.startswith('residual'):
            base=[q for q in r['queries'] if q['feedback']=='stock' and q['kind']!='lexical'];v=[(q['kind'],[e for e in q['events'] if e['phase']=='source'][-1]['prediction_residual']['mean']) for q in base];item['source_residual_auc']=auc([x[1] for x in v if x[0]=='known'],[x[1] for x in v if x[0]=='negative']);item['receiver_rows']=sum(len(q['receivers']) for q in r['queries'])
            item['receiver_ne_diff']={mode:sum(abs(x['receiver']['ne']-y['receiver']['ne'])>1e-8 for q0 in groups['stock'] for q in groups[mode] if q['i']==q0['i'] for x,y in zip([z for z in q0['events'] if z['phase']=='decoder'],[z for z in q['events'] if z['phase']=='decoder'])) for mode in ('residual','typed')}
        out.append(item)
    r=R[f'epistemic_{seed}'];rows=[d for q in r['queries'] if q['chemical']=='stock' and q['son_mode']=='stock' and q['arm']=='position_lease' for d in q['distributions']];thermo.append(dict(seed=seed,n=len(rows),same_logit_argmax_temperature_probe=True,average_conflict={k:statistics.mean(d['temperature_conflict'][k] for d in rows) for k in ('0.25','1.0','4.0')}))
    for q in r['queries']:
        if q['i'] not in (0,8,9,11) or q['arm']!='position_lease' or q['chemical']!='stock' or q['son_mode'] not in ('stock','ambiguity'):continue
        ex.append(dict(seed=seed,**compact(q),source=[z for z in q['calls'] if z['phase']=='source' and z['top_k']==5][0]['reason'],son=q['son_calls'],first_decision=dict(native_conflict=q['distributions'][0]['native_conflict'],temperature_conflict=q['distributions'][0]['temperature_conflict'],native_p1=q['distributions'][0]['p1']),source_confidence=[z['confidence'] for z in q['events'] if z['phase']=='source'],passive_grounding=q['epistemic']['generation_verification']))
# Actual range/calibration comparison on source-known vs unlicensed, NOT truth.
t=max(x['normalized'] for x in meta[0]['confidence_rows'] if x['kind']=='negative');shadow_threshold=dict(threshold=t,cal_known=sum(x['kind']=='known' and x['normalized']>t for x in meta[0]['confidence_rows']),cal_negative=sum(x['kind']=='negative' and x['normalized']>t for x in meta[0]['confidence_rows']),held_known=sum(x['kind']=='known' and x['normalized']>t for x in meta[1]['confidence_rows']),held_negative=sum(x['kind']=='negative' and x['normalized']>t for x in meta[1]['confidence_rows']))
summary=dict(source=PIN,runtime_source_sha256=DIGEST,archives=len(R),accounting=dict(tot),previous_cumulative=dict(physical_ticks=157124,test_passes=1320,sll=8349,verified_owners=2332),cumulative=dict(physical_ticks=157124+tot['physical_ticks'],test_passes=1320+162,sll=8349+tot['sll'],verified_owners=2332+tot['verified_owners']),tests=dict(native=123,native_skips=2,actual_receipt_tests=39,total=162),per_archive=account,motor=[dict(seed=s,arms=summary_arms(R[f'epistemic_{s}']),paired=paired(R[f'epistemic_{s}'])) for s in (193,194)],source_pulses=[dict(seed=s,arms=summary_arms(R[f'source_{s}']),paired=paired(R[f'source_{s}'])) for s in (193,194)],public=dict(seed=180,arms=summary_arms(R['public_180']),paired=paired(R['public_180'])),natural_licensed=dict(known_total=sum(q['known'] for q in all_base),known_complete=sum(q['actual_complete'] for q in all_base),negative_total=sum(not q['known'] for q in all_base),negative_nonempty=sum(not q['known'] and q['receipt']['actual_content_tokens']>0 for q in all_base),source_status=dict(source_status),source_before_motor=sum(q['source_available_before_motor'] for q in all_base),fully_position_supported=sum(q['receipt']['all_positions_supported'] for q in all_base),position_provenance=dict(collections.Counter(p['provenance'] for p in positions)),source_to_motor_ticks=[q['first_motor_tick']-q['source_tick'] for q in all_base]),native_scalar_calibration_193_to_194=calibrate(A[193],A[194]),temperature_diagnostic=thermo,meta=meta,meta_shadow_threshold=shadow_threshold,shadow_action=action,live_meta_readout=meta_live,typed_feedback=feedback,residual_feedback=residual,limitations=['Actual CPU experiments incl exact replays, not independent samples or unique memories.','Source proof and actual sequence completion not world truth or learned clarification. Native MetaHead predicts physical error proxy, not knowledge.','Only explicitly measured tree FEP targets counted; missing inference placeholder is not zero uncertainty. Normalized shadow local readout has no semantic supervision or release claim.','Chemical manipulations and research-only action slot are opt-in isolated no external action or default change. Initial observer errors on missing telemetry and transient unequal clock unarchived, excluded.'])
(D/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
excerpt=dict(source=PIN,native_observer=ex,actual_natural_source=[dict(seed=q['seed'],i=q['i'],kind=q['kind'],receipt=q['receipt'],actual=q['actual'],actual_complete=q['actual_complete'],source_tick=q['source_tick'],motor_tick=q['first_motor_tick'],features=q['features']) for q in all_base],meta_availability=meta,action=action,live_meta=meta_live,feedback=feedback,residual=residual)
(D/'evidence_excerpt.json').write_text(json.dumps(excerpt,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
(D/'LOCAL_RECEIPTS_SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in paths))
print(json.dumps({k:summary[k] for k in ('accounting','cumulative','natural_licensed','meta_shadow_threshold','temperature_diagnostic','typed_feedback','residual_feedback','shadow_action','live_meta_readout')},ensure_ascii=False,indent=2))
