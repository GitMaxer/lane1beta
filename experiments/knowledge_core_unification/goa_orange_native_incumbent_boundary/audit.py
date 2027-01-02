"""Read-only proof-boundary audit of existing native positive artifacts."""
import ast
import json
from hashlib import sha256
from pathlib import Path

M466_COMMIT='dc941598930c32857084e443c03d5f0bedd4edc1'
RACR_COMMIT='aa05ed1a466d3bafdaa805b7366ef921a59d864a'
CURRENT_COMMIT='21bdf3b44f7fcf6632fb9c5d3f94c9ae50ee06b6'
ARCHIVE_PINS={
'M466_NATIVE_CONTEXT_SOURCE_REVISION_RESULTS.json':'0f502a81d615a5db7b774446776c3e3bd248865631cd1ef410453c69d0f59a51',
'native_context_source_revision.py':'f19b0dff4318d72547a583bf360acea23697b702951b6fd76c35e584847df36a',
'ordered_native_role_readback.py':'6718f4db7c4feef4ede5add07c252b816e2b71d466101dff2a3d07f70286e176',
'native_smoke.py':'c6c1c2bd348e0fe8398893dd849d0dbb0c4751f13a623523f645584c6714332d',
'SOURCE_PINS.json':'2b3e42b31ed263bc6ebd173c5f809abc530be6741407ad4853cfb8d2b347c9c7',
'aggregate.json':'a1105610cc4fab15b6bb3dc79099d398474a613a3c79c51f6aa086c8ec091de8',
'racr_initial_aggregate.json':'f4a7017d758cb4dbb2d7bf38680d024222a1cd44ce18a7b95d0d89b7f9c497e3',
}
LOCAL_PINS={
'goa_orange_native_counterfactual/SUMMARY.json':'8cd082b2aeccf539c4690b9e6248c3eff70e3ff88ca7230a8c7959e6c0db27a3',
'goa_orange_native_threshold/SUMMARY.json':'3ea407b56346df3801b8d82271bc21aee594fb2d47e002daccffeca902841729',
'goa_orange_native_conjunction/SUMMARY.json':'b44cefa1d0032b5ae3543646fe0e1838d26c00cf2fa5a0f64620bc3722fb665a',
'goa_orange_native_recovery_full/SUMMARY.json':'be72f696a0dbb76978bf6ef3b0b0356153988e004bb836429ecbb8dcb994ecfc',
}

def checked(root,pins):
    out={}
    for path,pin in pins.items():
        raw=(Path(root)/path).read_bytes()
        if sha256(raw).hexdigest()!=pin:raise ValueError('not exact source artifact')
        out[path]=raw
    return out


def local_prior(root):
    data=tuple(json.loads(x)for x in checked(root,LOCAL_PINS).values())
    n2,n3,n5,n10=data
    crossings=tuple(x for x in n3['comparisons']if not x['same_outcome'])
    # Outcomes stay identical; the threshold event is a physical distinction.
    if crossings:raise ValueError('native outcome changed outside pinned evidence')
    by=n3['by_fraction']
    return dict(n2=dict(field_qualified=n2['g05_qualified_selections'],matched_positive_slots=n2['matched_positive_slots'],
                        changed_spikes=n2['changed_spikes'],changed_response=n2['changed_response'],semantic=n2['semantic_qualified']),
                n3=dict(held_owners=n3['held_owners'],matched_positive_slots=sum(v['positive_slots']for v in by.values()),
                        full_cap_spike_flips=by['1.0']['actual_spike_flips'],
                        lower_cap_spike_flips=sum(v['actual_spike_flips']for k,v in by.items()if k!='1.0'),
                        changed_responses=sum(v['changed_responses']for v in by.values()),old_positive=n3['old_positive_count'],semantic=n3['semantic_qualified']),
                n5=dict(whole_records=n5['complete_whole_record'],retained_positive_checks=n5['retained_positive_checks'],
                        distinct_discriminative_skill=n5['discriminative_skill_qualified'],semantic=n5['native_semantic_utility_qualified']),
                n10=dict(owners=n10['owner_count'],native_reads=n10['public_native_reads'],qualified=n10['qualified'],goa=n10['goa_exposure']))


def review(archive_root,local_root):
    x=checked(archive_root,ARCHIVE_PINS)
    m=json.loads(x['M466_NATIVE_CONTEXT_SOURCE_REVISION_RESULTS.json']);c=m['context_revision']
    stages=[stage for row in c['cases']for stage in row['stages']]
    if not all(s['correct'] and s['evidence']['all_parts_completed'] and s['evidence']['continuous']
               and s['evidence']['rollback_exact'] and len(s['evidence']['rows'])==2
               and all(r['learned_eos'] and r['native_surface_verified'] and r['eventless_decisions']==0 for r in s['evidence']['rows'])for s in stages):
        raise ValueError('M466 archived sequential eligibility changed')
    model=ast.unparse(ast.parse(x['native_context_source_revision.py']))
    readback=ast.unparse(ast.parse(x['ordered_native_role_readback.py']))
    smoke=ast.unparse(ast.parse(x['native_smoke.py']))
    if "chosen = [lookup[k]['prompt'] for k in p[i].roles]"not in model or 'ev = readback(core, tuple(chosen)'not in model or 'core.pure_neural_generate_response(prompt'not in readback or 'core.close()'not in smoke:
        raise ValueError('prior source protocol differs')
    racr=json.loads(x['aggregate.json']);initial=json.loads(x['racr_initial_aggregate.json'])
    prior_rows=[]
    for seed,entry in racr['seeds'].items():
        old=initial['seeds'][seed]['smoke'];s=entry['smoke'];v=entry['receiver']
        if old!=s or not s['memory_unchanged'] or not v['bank_unchanged']:raise ValueError('historical smoke changed')
        single=s['modes']['role_CB'];mixed=s['modes']['mixed_role_CB']
        prior_rows.append(dict(seed=seed,acquired=s['acquired'],same_page_positive=single['exact_role_doses'],
                         mixed_positive=mixed['exact_role_doses'],
                         role_fallback=single['source_fallback_doses']+mixed['source_fallback_doses'],
                         mixed_pair_matched=s['composition_differential']['paired'],
                         mixed_equal_dose=s['composition_differential']['dose_matched'],
                         mixed_spike_difference=s['composition_differential']['spikes_distinct'],
                         mixed_mesh_difference=s['composition_differential']['mesh_distinct'],
                         receiver_held_rows=v['held_contrast']['matched'],
                         receiver_held_spike_difference=v['held_contrast']['spikes_distinct'],
                         receiver_held_source_tag_difference=v['held_contrast']['mesh_source_distinct'],
                         receiver_correct={name:r['complete']for name,r in v['roles'].items()if r['attempts']>0}))
    return dict(m466=dict(commit=M466_COMMIT,owner=m['seed'],train_ticks=m['train_ticks'],acquired_single=m['acquired_single'],
                          sequential_correct=sum(s['correct']for s in stages),sequential_attempts=len(stages),
                          sequential_ticks=sum(s['evidence']['physical_ticks']for s in stages),joint_correct=m['joint']['completed_correct'],
                          joint_attempts=m['joint']['case_count'],changed_keys=c['unique_changed'],protected_keys=c['unique_protected'],
                          route_changes=sum(r['stages'][0]['roles']!=r['stages'][1]['roles']for r in c['cases'])),
                racr=dict(commit=RACR_COMMIT,rows=prior_rows,source_pin_count=len(json.loads(x['SOURCE_PINS.json'])['git_blob_sha1'])),
                local_prior=local_prior(local_root),current_commit=CURRENT_COMMIT,
                live_owner_currently_qualified=False,live_external_nonzero_association=False,
                new_physical_ticks=0,semantic_witness=False,execution_permitted=False)


if __name__=='__main__':
    import sys
    print(json.dumps(review(sys.argv[1],sys.argv[2]),indent=2,sort_keys=True))
