"""Static current stock and historical positive target compatibility preflight.

No runtime owner creation, fake Page/Event, role selection, physical ticks,
learning or authorization. A future live admission needs independent evidence,
not a fabricated constructor from these diagnostic archive records.
"""
import ast
import json
from hashlib import sha256
from pathlib import Path

CURRENT='21bdf3b44f7fcf6632fb9c5d3f94c9ae50ee06b6'
ARCHIVE_PINS={
'p390-summary.json':'2bd60d3677aca8befd586fa5a645dc9ed0849cd49f7823f7cbda570f52436d96',
'p390-hkb-native.py':'db2428afbf80bcbc8483237b8a068c45038c5bf60b8a64063037c10d7a3c94f2',
'p347-results.json':'10e538c793c936b4bbb3049bccd96652ca4093cea4d75bf8e7c946056bfb4485',
'nkb3-report.md':'0513925587a505c40469a594b8d704e9ef54a4fc3be8696647bf9c4f40600cbe',
}
STOCK_PINS={
'ziwago/memory/native_knowledge_core.py':'ffc50b78098bac4bec36b0c4b31872f734acae64e7238c61de94fa5cec8b15dd',
'ziwago/memory/native_knowledge_port.py':'4b5602dd544b60ffa30dc7e12c7f64e6419ecd99a65ad696faa374da41e373e9',
'ziwago/memory/native_role_resonance.py':'e0680e3b92e7b26a3aad73f60a6ff7017ce799285377571078361e772ebeec63',
'tests/test_native_knowledge_core.py':'8630263ddc87ad29aabc965aab816c970aa29df8610df37d707d9f33f73274b2',
'tests/test_native_role_resonance.py':'4d3ca3d9bf1ad36511d7eaec0ef78cf21eadc1f411110be5d1aad5a0076a56dd',
}

def checked(root,pins):
    out={}
    for path,pin in pins.items():
        raw=(Path(root)/path).read_bytes()
        if sha256(raw).hexdigest()!=pin:raise ValueError('pinned source/archive changed, review before qualification')
        out[path]=raw
    return out


def _fun(raw,name):
    nodes=[x for x in ast.walk(ast.parse(raw))if isinstance(x,ast.FunctionDef)and x.name==name]
    if len(nodes)!=1:raise ValueError('missing or ambiguous function')
    return ast.unparse(nodes[0])


def stock_plan(root):
    x=checked(root,STOCK_PINS)
    bank=x['ziwago/memory/native_knowledge_core.py'];port=x['ziwago/memory/native_knowledge_port.py'];role=x['ziwago/memory/native_role_resonance.py']
    plan=_fun(bank,'plan');active=_fun(port,'afferent');session=_fun(role,'role_session')
    scope=_fun(port,'knowledge_session');learn=_fun(port,'learn_observed')
    role_ast=ast.parse(role)
    window=[x for x in role_ast.body if isinstance(x,ast.ClassDef)and x.name=='RoleWindow']
    if len(window)!=1:raise ValueError('role window missing')
    window=ast.unparse(window[0])
    core_test=ast.unparse(ast.parse(x['tests/test_native_knowledge_core.py']))
    role_test=ast.unparse(ast.parse(x['tests/test_native_role_resonance.py']))
    checks={
        'stock_C_static_ranking_without_replacing_activation':"if adaptive else np.zeros(self.zones)"in plan and "adaptive=s.mode in ('CB', 'observe')"in window,
        'stock_C_zero_gain_control_available':'max_gain' in active and 'max_gain' in scope and 'min(self.session.max_gain, self.session.core.gain(z))'in active and 'number(max_gain, 0, 0.2)'in ast.unparse(ast.parse(port)),
        'acquired_role_cannot_override_activation_source':'activation_source is not None and (view is not None or activation_source.layout != bank.layout)'in session,
        'actual_stock_acquisition_uses_local_event':'e.spikes and e.mesh_tags and e.local_delivery' in learn and 'self.core.acquire('in learn,
        'stock_core_unit_event_fixture_not_actual_physiology':'return Event(c.fingerprint, t, z, spikes, tags, energy, delivery)'in core_test,
        'stock_role_unit_scope_fake_owner_not_actual_physiology':'SimpleNamespace(moe_cortex=SimpleNamespace(n_columns=1, columns=[]))'in role_test,
    }
    if not all(checks.values()):raise ValueError('stock preflight changed; new review required')
    return checks


def review(archive_root,repo_root):
    x=checked(archive_root,ARCHIVE_PINS)
    p390=json.loads(x['p390-summary.json']);p347=json.loads(x['p347-results.json'])
    plume=ast.unparse(ast.parse(x['p390-hkb-native.py']))
    if 'cls.compute_clause_attractor_poles = poles'not in plume or 'p.add_argument(\'--checkpoint\''not in plume:
        raise ValueError('P390 read mechanism changed')
    if 'Old prompt, каждая рука | 0/2 | 0/2'not in x['nkb3-report.md'].decode():
        raise ValueError('NKB3 prior qualification changed')
    return dict(current_commit=CURRENT,stock_available=stock_plan(repo_root),
        p390=dict(owner='fresh12623',physical_ticks=p390['physical_ticks'],old_retention=p390['old_retention'],
                  same_tick_sham_matches=p390['paired']['sham_equal_response_ticks'],
                  positive_source_bridge=True,stock_post_ca3_acquired_lease=False,pre_ca3_query_hook=True,
                  requires_historical_checkpoint=True,current_live_owner=False),
        p347=dict(historical_owner='12047',retention_gate=p347['owner12047']['old_gate'],
                  preservation=p347['owner12047']['preserved'],current_live_owner=False),
        nkb3=dict(actual_acquired_pages=4,old_positive_before_intervention=0,free_content_qualified=False),
        prerequisites=dict(
            live_current_owner_and_frozen_parent=False,
            independently_positive_current_old_targets=False,
            two_actual_source_acquisitions_same_scope_current=False,
            exact_current_source_and_actual_acquisition_lane_receipt=False,
            actual_positive_delivery_on_relevant_role_slot=False,
            distinct_role_source_control_live_equal_zone=False,
            measured_equal_dose_and_actual_input_parity=False,
        ),
        candidate_fixture_policy='reject before new training or read; preserve historical positive evidence',
        status='not_admitted_preflight',new_physical_ticks=0,source_authority=False,execution_permitted=False,
        semantic_witness=False)


if __name__=='__main__':
    import sys
    print(json.dumps(review(sys.argv[1],sys.argv[2]),indent=2,sort_keys=True))
