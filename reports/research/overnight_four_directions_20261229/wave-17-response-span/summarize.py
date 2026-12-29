"""Transparent compact metrics/excerpts from the 43 archived actual native runs."""
import collections,hashlib,json,statistics
from pathlib import Path
D=Path(__file__).parent
PIN='4aa429014f4a06ddc96b5140081389e98d477b6b'
SOURCE_SHA='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71'
FIELDS=('physical_ticks','training_ticks','sll','verified_owners','public_calls','teacher_calls')
R={};account={};tot=collections.Counter();receipts=[]
for p in sorted(D.glob('*.json')):
    x=json.loads(p.read_text());r=x.get('result',{})
    if not all(k in r for k in FIELDS):continue
    assert x['source']==PIN and x['runtime_source_sha256']==SOURCE_SHA
    R[p.stem]=r;account[p.name]={k:r[k] for k in FIELDS};tot.update(account[p.name]);receipts.append(p)
assert len(R)==43 and tot['physical_ticks']==31392 and tot['sll']==2645 and tot['verified_owners']==148

def compact_free(q):return {k:q[k] for k in ('source','history','targets','decisions','bytes_hex','expected_hex','literal_equal','observed_eos','complete','finish','ticks')}
def score_free(rows):return dict(n=len(rows),byte_complete=sum(q['complete'] for q in rows),byte_equal=sum(q['literal_equal'] for q in rows),observed_eos=sum(q['observed_eos'] for q in rows),exact_ids=sum(q['decisions']==q['targets'] for q in rows),first_correct=sum(bool(q['decisions'] and q['decisions'][0]==q['targets'][0]) for q in rows))
def stats(xs):
    return dict(boundaries=len(xs),equal_clock=sum(x['clock_equal'] for x in xs),equal_input=sum(x['input_equal'] for x in xs),equal_logits=sum(x['logits_equal'] for x in xs),equal_states={k:sum(x['state_equal'][k] for x in xs) for k in ('ec','dg','ca3','context','prediction_sha')},feature_cos_mean=statistics.mean(x['feature_cos'] for x in xs if x['feature_cos'] is not None))
matched=[];common=[];cross=[]
for seed in (187,188,189):
    a,b=[R[f'actual_{seed}_{z}'] for z in ('ref','alt')];assert a['checkpoint']==b['checkpoint']
    arm=[]
    for r in (a,b):
        rows=[z for c in r['comparisons'] for z in c['common']];common.extend(rows)
        roles=[c for c in r['comparisons'] if not c['history']];cross.extend(dict(seed=seed,arm=r['arm'],family=c['i'],role_a=c['role_a'],role_b=c['role_b']) for c in roles)
        teacher_rows=[x for q in r['teacher'] for x in q['rows']]
        arm.append(dict(arm=r['arm'],training_ticks=r['training_ticks'],sll=r['sll'],free=score_free(r['free']),joint_boundary=stats(rows),nonzero=stats([x for x in rows if x['offset']>0]),teacher_rows=len(teacher_rows),teacher_rank1=sum(x['rank']==1 for x in teacher_rows),native_status=dict(collections.Counter(x['evidence']['status'] for x in teacher_rows))))
    matched.append(dict(seed=seed,initial_checkpoint_exact=True,specs=a['specs'],arms=arm))
nonzero=[z for z in common if z['offset']>0];equal_clock_nonzero=[z for z in nonzero if z['clock_equal']]
a,b=[R[f'actual_187_{z}'] for z in ('canonical','canonicalized_alt')];assert {k:v for k,v in a.items() if k!='arm'}=={k:v for k,v in b.items() if k!='arm'}
ctx=[];context_excerpt=[]
for seed in (190,191):
    r=R[f'contexts_{seed}'];g=[q for q in r['queries'] if q['guard']];bad=[x['evidence'] for q in g for x in q['rows'] if x['evidence']['certificate']['status']!='exact_native_prefix'];allowed=[x['evidence'] for q in g for x in q['rows'] if x['evidence']['certificate']['status']=='exact_native_prefix']
    ctx.append(dict(seed=seed,training_attempts=len(r['train'])-1,accepted=sum(x['accepted'] for x in r['train'][1:]),duplicate_refused=sum(not x['accepted'] for x in r['train'][1:]),multiplicity=r['multiplicity'],guard_first_admission=dict(collections.Counter(q['first_admission'][1] for q in g)),unlicensed_position_rows=len(bad),unlicensed_raw_positive=sum(bool(e['raw_votes']) for e in bad),unlicensed_used_positive=sum(bool(e['used_votes']) for e in bad),exact_position_rows=len(allowed),exact_used_positive=sum(bool(e['used_votes']) for e in allowed),free_complete={str(arm):sum(q['complete'] for q in r['queries'] if not q['teacher'] and q['guard']==arm) for arm in (False,True)}))
    for q in g:
        if q['kind'] in ('alternate_under_ref','same_bytes_ambiguous','deduped_new_context','own_ref'):
            context_excerpt.append(dict(seed=seed,kind=q['kind'],source=q['source'],history=q['history'],targets=q['targets'],first_admission=q['first_admission'],rows=[dict(prefix=z['prefix'],before=z['before'],after=z['after'],raw_status=z['evidence']['raw_status'],native_positive_count=len(z['evidence']['raw_votes']),certificate=z['evidence']['certificate'],licensed_status=z['evidence']['licensed_status'],used_votes=z['evidence']['used_votes']) for z in q['rows']]))
cue=[]
for seed in (187,189):
    r=R[f'cue_{seed}'];arms=[]
    for arm in ('native','canonical_last','ordered_byte'):
        c=[x for x in r['comparisons'] if x['arm']==arm];ref=[x for z in c for x in z['references']];non=[x for z in c for x in z['common'] if x['offset']>0]
        arms.append(dict(arm=arm,reference_equal=sum(x['same'] for x in ref),reference_total=len(ref),nonzero=stats(non),free=score_free([q for q in r['queries'] if q['arm']==arm and not q['teacher']])))
    cue.append(dict(seed=seed,arms=arms))
ret=[];cue_transfer=[]
for seed,mode in ((182,'standard'),(184,'early')):
    r=R[f'retention_{seed}'];ret.append(dict(seed=seed,arms={a:dict(n=sum(q['arm']==a for q in r['queries']),complete=sum(q['correct'] for q in r['queries'] if q['arm']==a)) for a in sorted(set(q['arm'] for q in r['queries']))}))
    r=R[f'cue_transfer_{seed}_{mode}'];cue_transfer.append(dict(seed=seed,arms={a:dict(post_controls=sum(q['correct'] for q in r['post_controls'] if q['kind']==a),known_complete=sum(q['decoder']==q['expected'] for q in r['queries'] if q['kind']==a and q['expected'] is not None),known_total=6) for a in ('stock','canonical_last','ordered_byte')}))
qualified=[];suffix=[];frequency=[];group=[]
for stem,r in R.items():
    if stem.startswith('qualified_'):qualified.append(dict(seed=r['seed'],arm=r['arm'],cases=r['cases'],replay=r['replay']['identical'],prior_archive_available=r['seed'] in (175,180),canonical_id_control_accepted=r['baseline']['accepted'],training_ticks=r['training_ticks'],sll=r['sll'],**score_free(r['free'])))
    elif stem.startswith('suffix_credit_'):suffix.append(dict(seed=r['seed'],arm=r['arm'],**score_free(r['free'])))
    elif stem.startswith('frequency_') and 'scaled' in r:frequency.append(dict(seed=r['seed'],scaled=r['scaled'],gain_factor_counts=dict(collections.Counter(u['factor'] for u in r['updates'])),**score_free(r['free'])))
    elif stem.startswith('group_'):group.append(dict(seed=r['seed'],arm=r['arm'],freq=r['freq'],gain_factor_counts=dict(collections.Counter(u['factor'] for u in r['updates'])),**score_free(r['free'])))
transfer=[];transfer_excerpt=[]
for seed in (193,194):
    r=R[f'frequency_transfer_{seed}'];ar={}
    for arm in ('stock','guard','head','position_lease'):
        kn=[q for q in r['queries'] if q['arm']==arm and q['kind']=='known'];ne=[q for q in r['queries'] if q['arm']==arm and q['kind']=='negative'];evs=lambda qs:[e for q in qs for d in q['distributions'] for e in d['evidence']]
        ar[arm]=dict(known_complete=sum(q['byte_complete'] for q in kn),known_total=len(kn),negative_total=len(ne),known_lease_match=sum(q['lease_owner']==q['expected_owner'] for q in kn) if arm=='position_lease' else None,negative_lease=sum(q['lease_owner'] is not None for q in ne),negative_positive_memory_rows=sum(bool(e['votes']) for e in evs(ne)),negative_positive_head_rows=sum(bool(e['head']) for e in evs(ne)),negative_nonempty_generations=sum(bool(q['decoder'] and q['decoder'][0]!=50256) for q in ne))
    transfer.append(dict(seed=seed,post_control_complete=sum(q['complete'] for q in r['controls']),projector_unchanged=r['projector_before']==r['projector_after'],new_conditional_writes=len(r['owners']),arms=ar))
    for q in r['queries']:
        if q['arm'] not in ('stock','head','position_lease') or q['i'] not in (0,7,8):continue
        transfer_excerpt.append(dict(seed=seed,arm=q['arm'],i=q['i'],kind=q['kind'],variant=q['variant'],source=q['source'],history=q['history'],target_owner=q['expected_owner'],lease=q['lease_owner'],expected=q['expected'],actual=q['decoder'],produced_bytes_hex=q['produced_bytes_hex'],expected_bytes_hex=q['expected_bytes_hex'],actual_eos=q['observed_eos'],complete=q['byte_complete'],ticks=q['ticks'],first_position_memory=q['distributions'][0]['evidence'][0]['status']))
summary=dict(source=PIN,runtime_source_sha256=SOURCE_SHA,archive_runs=len(R),accounting=dict(tot),previous_cumulative=dict(physical_ticks=125732,test_passes=1215,sll=5704,verified_owners=2184),cumulative=dict(physical_ticks=125732+tot['physical_ticks'],test_passes=1215+105,sll=5704+tot['sll'],verified_owners=2184+tot['verified_owners']),tests=dict(span=56,followups=31,native_candidate_suite=18,total=105,baseline_failure='test_stored_episode_with_nonpositional_id_votes_in_real_decoder: incoherent current IDs=[] with nonempty scores; native fail-closed invalid_recall_receipt. Fixed test only, not runtime.',candidate_commit='881640b47a8521625e798e6712be5c869c21499b'),per_archive=account,matched_native=matched,all_boundaries=stats(common),nonzero_boundaries=stats(nonzero),equal_clock_nonzero=stats(equal_clock_nonzero),role_crossing=cross,canonical_replay=dict(exact=True,training_ticks=a['training_ticks'],sll=a['sll'],alt_unprepared_training_ticks=R['actual_187_alt']['training_ticks'],free=score_free(a['free'])),context_guard=ctx,stable_cues=cue,qualified_retention=ret,cue_transfer=cue_transfer,qualified_preparation=qualified,suffix_span_credit=suffix,frequency_credit=frequency,four_group=group,frequency_transfer=transfer,trace_completion=[x['verified_completion'] for x in R['trace_193_scaled']['queries']],limitations=['CPU only; repeats count real physical execution, not independent samples or unique memories.','Literal bytes are not paraphrase/role semantics/physiological equivalence.','Native display-normalized short-answer scorer is distinct; false rejection here is the older canonical token-ID diagnostic, not proven production evaluator bug.','Frequency scaling is local role/target group conditioning; group size four remains incomplete.','Negative memory provenance is not global epistemic abstention.','Prepared pair only explicit fresh complete unaddressed records; no historical migration.','Initial prepared replay used tuple-vs-JSON list comparison; corrected normalized equality exact, unarchived initial runs excluded from totals.'])
(D/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
# Selected actual evidence, no opaque archives or unverified generated output.
a=R['actual_187_ref'];q=[x for x in a['teacher'] if x['source']=='emit first literal' and not x['history']]
ex=dict(source=PIN,raw_teacher_crossing=dict(spec=a['specs'][0],comparison=a['comparisons'][0],paths=[dict(targets=x['targets'],ticks=x['ticks'],rows=[dict(prefix=z['prefix'],offset=z['offset'],before=z['before'],after=z['after'],target=z['target'],input=z['input'],logit_sha=z['logit_sha'],rank=z['rank'],raw_status=z['evidence']['status']) for z in x['rows']]) for x in q]),context_examples=context_excerpt,prepared_vs_alt=[dict(archive=stem,replay=R[stem]['replay']['identical'],free=[compact_free(q) for q in R[stem]['free']]) for stem in ('qualified_175_prepared','qualified_175_raw_alt','qualified_180_raw_alt','qualified_180_raw_shared_suffix','qualified_180_prepared')],frequency_examples=[dict(archive=stem,gain_rows=[u for u in R[stem]['updates'] if u['wave']==1],free=[compact_free(q) for q in R[stem]['free']]) for stem in ('frequency_193_native','frequency_193_scaled','frequency_194_scaled','frequency_180_scaled')],native_trace=summary['trace_completion'],frequency_transfer_examples=transfer_excerpt)
(D/'evidence_excerpt.json').write_text(json.dumps(ex,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
(D/'LOCAL_RECEIPTS_SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in receipts))
print(json.dumps(dict(accounting=summary['accounting'],cumulative=summary['cumulative'],nonzero=summary['nonzero_boundaries'],equal_clock_nonzero=summary['equal_clock_nonzero'],ctx=ctx,stable=cue,frequency=frequency,group=group,transfer=transfer),ensure_ascii=False,indent=2))
