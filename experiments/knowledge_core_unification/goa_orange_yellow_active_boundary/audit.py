"""Read-only pinned GY23 archive/source audit, never physical authorization."""
import ast
import json
from hashlib import sha256
from pathlib import Path

YELLOW_SHA='bdc2db9e6c22477ef4eab0a8937595483c12745d'
ORANGE_SHA='21bdf3b44f7fcf6632fb9c5d3f94c9ae50ee06b6'
NATIVE_TREE='9358e3951e07ea2ecfe53f6776d7373780f39ed5'
YELLOW_PINS={
'STOCK_SEEDED_MULTI_SOURCE_CORRELATION_RESULTS.json':'b729797e11a667a953a681e4f8caa366086465d67cb03a92998f8166e7ee9eb4',
'selected_acquisition_lane.py':'d048517fbd072d279f570b8442f9c1f395a0fe8e976d1c3f2f4acf6858364bcd',
'source_correlation.py':'a63b289ee1ad81bce4f680756ac606dbdb88c5141631c2bdae0c8a0809e21ce3',
'test_stock_seeded_multisource_correlation_optional.py':'2f29d96400628bd6b653324756c97b6c1b85a88642bc6fcb562ec87bb994da46',
}
NATIVE_PINS={
'native_knowledge_port.py':'4b5602dd544b60ffa30dc7e12c7f64e6419ecd99a65ad696faa374da41e373e9',
'native_knowledge_coordinates.py':'9d786174c8b97adf3182226557b23e0abfdc5da736d8843053f8bef605d1f439',
'native_role_resonance.py':'e0680e3b92e7b26a3aad73f60a6ff7017ce799285377571078361e772ebeec63',
}

def checked_files(root,pins):
    out={}
    for name,pin in pins.items():
        raw=(Path(root)/name).read_bytes()
        if sha256(raw).hexdigest()!=pin:raise ValueError('source bytes not exact pinned archive/source')
        out[name]=raw
    return out


def _function(tree,name):
    matches=[n for n in ast.walk(tree)if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))and n.name==name]
    if len(matches)!=1:raise ValueError('ambiguous pinned source function')
    return matches[0]


def _raising_predicate(function,message):
    matches=[]
    for node in ast.walk(function):
        if isinstance(node,ast.If) and any(isinstance(c,ast.Raise)and message in ast.unparse(c)for c in node.body):
            matches.append(ast.unparse(node.test))
    if len(matches)!=1:raise ValueError('pinned source predicate missing')
    return matches[0]


def native_contract(native_files):
    port=ast.parse(native_files['native_knowledge_port.py'])
    role=ast.parse(native_files['native_role_resonance.py'])
    coords=ast.parse(native_files['native_knowledge_coordinates.py'])
    afferent=_function(port,'afferent')
    positive=[]
    for node in ast.walk(afferent):
        if isinstance(node,ast.If) and any(isinstance(c,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='cap'for t in c.targets)for c in node.body):
            positive.append(ast.unparse(node.test))
    if len(positive)!=1:raise ValueError('active delivery gate missing')
    cap=[ast.unparse(c.value)for c in ast.walk(afferent)if isinstance(c,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='cap'for t in c.targets)]
    if len(cap)!=1:raise ValueError('active gain cap missing')
    finish=ast.unparse(_function(port,'finish'));learn=ast.unparse(_function(port,'learn_observed'))
    role_session=ast.unparse(_function(role,'role_session'));validate=ast.unparse(_function(coords,'validate'))
    checks={
        'active_delivery_gate':positive[0],
        'active_gain_cap':cap[0],
        'observe_event_local_delivery_not_positive_dose':"r['dose'] > 0 or s.mode == 'observe'"in finish,
        'observe_event_label_separate_from_delivered_record':"'observed_source' if s.mode == 'observe' else r['record']"in finish,
        'native_learn_observed_source_filter':"e.read_record in ('source', self.source.fingerprint, 'observed_source')"in learn,
        'native_role_lease_before_after':role_session.count('view.validate(lease, owner=owner, bank=bank)')==2,
        'native_role_public_frame_rows_only':'result.extend(s.windows)'in role_session and 'result.extend(s.events)'not in role_session,
        'native_lease_bank_revision_context':'lease.bank_revision != self._bank.revision' in validate and 'lease.context_epoch != self._epoch' in validate,
    }
    if not all(v for k,v in checks.items()if isinstance(v,bool)):raise ValueError('stock/native interface predicate mismatch')
    return checks


def review(yellow_dir,native_dir):
    yellow=checked_files(yellow_dir,YELLOW_PINS);native=checked_files(native_dir,NATIVE_PINS)
    selected=ast.parse(yellow['selected_acquisition_lane.py'])
    verify=_function(selected,'verify_selected_acquisition')
    fallback=_raising_predicate(verify,'selected acquisition observed an existing Page')
    observe=_raising_predicate(verify,'observe-only physical input receipt required')
    correlation=ast.unparse(ast.parse(yellow['source_correlation.py']))
    if 'verify_selected_acquisition(' not in correlation:raise ValueError('correlation gate not called')
    fixture=ast.unparse(ast.parse(yellow['test_stock_seeded_multisource_correlation_optional.py']))
    if "native_knowledge_session(bank, source, mode='observe', budget=2)"not in fixture or "role_session(core, bank, view=view, lease=lease, mode='observe', budget=2, record_dendrites=False)"not in fixture:
        raise ValueError('fixture no longer same observe path')
    data=json.loads(yellow['STOCK_SEEDED_MULTI_SOURCE_CORRELATION_RESULTS.json'])
    owners=data['canonical_cue_panel'];rows=[]
    for owner in owners:
        if not (owner['fixture_only'] and owner['typed_preflight'] and owner['stock_state_unchanged'] and not owner['execution_permitted'] and owner['additional_physical_ticks']==0):
            raise ValueError('fixture archive scope mismatch')
        for a in owner['lessons']:
            if not (a['source_fallback'] and a['canonical_exact_stock'] and a['acquired_page_carrier_match'] and a['correlation'] and a['hkb_commit'] and a['observed_source_stamp_match'] and a['actual_lane']=='source' and a['dose']==0.0 and a['tile']==0):
                raise ValueError('not the pinned observe-only archive arm')
            rows.append({k:a[k]for k in ('seed','lesson','event_key','original_capture_receipt','actual_lane','kind','tile','dose','ticks','actual_tick_calls','actual_frame_captures','eventful','spikes','mesh','energy','precommit_pages','canonical_source_fingerprint')})
    raw=data['raw_cue_negative_previous_run']
    totals=dict(owners=len(owners),acquisitions=len(rows),actual_ticks=sum(a['ticks']for a in rows),
                actual_tick_calls=sum(a['actual_tick_calls']for a in rows),actual_frame_captures=sum(a['actual_frame_captures']for a in rows),
                eventful=sum(a['eventful']for a in rows),unique_event_keys=len({a['event_key']for a in rows}),
                unique_capture_receipts=len({a['original_capture_receipt']for a in rows}),ordered_preflight_role_lanes=sum(a['ordered_role_lanes']for a in owners),
                negative_controls=sum(len(a['refusals'])for a in owners),positive_dose_selected_lanes=sum(a['dose']>0 for a in rows),
                additional_goa_ticks=sum(a['additional_physical_ticks']for a in owners),
                raw_initial_failures=len(raw['failures']),raw_initial_tick_denominator=raw['actual_ticks_exported'],
                raw_initial_frame_denominator=raw['actual_receipt_counts_exported'])
    return dict(yellow_commit=YELLOW_SHA,orange_commit=ORANGE_SHA,native_tree=NATIVE_TREE,
        pinned_archive_only=True,totals=totals,rows=rows,selected_fallback_refusal_predicate=fallback,
        selected_observe_refusal_predicate=observe,native_contract=native_contract(native),
        causal_nonzero_eligible=False,new_physical_ticks=0,execution_permitted=False,
        semantic_witness=False,production_association_permitted=False)


if __name__=='__main__':
    import sys
    print(json.dumps(review(sys.argv[1],sys.argv[2]),indent=2,sort_keys=True))
