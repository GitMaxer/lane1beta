"""Profile actual native writable owners without claiming all-organ training.

The module inventory is observational. Registered adapters are constrained
proposals, not proof of assimilation, executable curricula or learned skill.
"""
from __future__ import annotations

from ziwago.organism.trainer_handoff import _quiescent, data_sha256, runtime_source_sha256
from ziwago.organism.native_slot_bundle import _inventory


PROFILES = {
    'SYNTAX_BA44': ('syntax and compositional order','human frame/span supervision; grammatical contrasts','active/passive, negation, unseen compositions'),
    'LEXICAL_SEMANTICS': ('role and sense grounding','FrameNet, relation contrasts, verified sense definitions','new fillers, paraphrases, ambiguity'),
    'ENCYCLOPEDIC_FACTS': ('factual relations and definitions','CC0 Wikidata and rights-cleared educational passages','unseen entities, contradictions, source grounding'),
    'PRAGMATIC_DIALOG': ('requests and dialogue state','source-cleared dialogue/instructions, complete histories','multi-turn requests, reference, unsupported answer'),
    'NARRATIVE_EPISODIC': ('sequence and episode order','rights-cleared narratives and genuine chronological events','reordered episodes, delays, missing cues'),
    'CAUSAL_PHYSICS': ('cause/effect and predictions','ATOMIC and QASC with provenance, licensed education','counterfactual direction, interventions, multi-hop'),
    'THEORY_OF_MIND': ('perspective and context','ATOMIC social inferences, controlled perspective tasks','agent/recipient reversal, false belief, uncertainty'),
    'EXECUTIVE_PFC': ('goal sequencing and instruction constraints','verifiable tasks with independently checked outcomes','constraint following, replanning, compositional rules'),
}

NON_ADAPTERS = (
    ('memory_ca3_lexical','external append compiler exists; no checked shape-changing live install or persistent origin lifecycle'),
    ('hippocampus_dg_ca3_temporal','needs exact native cue/transition captures and separate adapter'),
    ('role_basis_and_input_encoder','offline geometry experiments; no native slot adapter'),
    ('syntax_tdr_dendritic_readout','native consumers exist; no staged adapter for these owners'),
    ('working_memory_dht_ppr','memory/context state requires separate lifecycle contract'),
    ('interzone_connectors_router','fixed topology and routing not part of native owner fit'),
    ('physiology_chemistry_homeostasis','measure as dynamics; do not ingest pretrained knowledge as arbitrary state'),
    ('action_son_motor_meta','verify real native consumers and offline objective before slots'),
    ('sensory_skills_concepts_other_modalities','future typed adapters; names alone are not implemented'),
)


def _ideal_dimension(value, constraint):
    """Geometry of ideal equality constraints, not measured functional rank.

    The native validator accepts finite normalization tolerances; these are
    dimensions of the ideal normalized strata, not of their thickened sets.
    """
    kind=constraint['kind']
    if kind=='cortical_slow':
        n=int(constraint['mutable'].sum()) if constraint['high']>constraint['low'] else 0
        return n, 'box_mutable_coordinates'
    if kind=='mesh_weight':
        row_counts=constraint['support'].sum(dim=-1)
        n=int((row_counts-1).clamp_min(0).sum())
        return n, 'fixed_positive_support_unit_sum_rows'
    if kind=='projector':
        # A nonzero normalized D-vector lies on a (D-1)-sphere. A zero
        # column is a separate stratum; later activation is allowed by the
        # general adapter but must not be interpreted as a tangent at zero.
        return max(0,value.shape[0]-1)*value.shape[1], 'unit_column_spheres_maximal_stratum'
    raise ValueError('unknown native module kind')


def _potential_shared_storage(flat):
    by_storage={}
    for (slot,name),t in flat.items():
        if t.numel()==0:continue
        key=(str(t.device),t.untyped_storage().data_ptr())
        by_storage.setdefault(key,[]).append(f'{slot}/{name}')
    # Pointer identity is used only during observation, never serialized.
    return sorted(sorted(names) for names in by_storage.values() if len(names)>1)


def describe_training_inventory(core):
    _quiescent(core)
    owners,paths,flat,constraints,kinds=_inventory(core)
    rows=[]
    for address,weights in owners.items():
        fields=[]
        for name,value in weights.items():
            c=constraints[address][name]
            if c['kind']=='cortical_slow':entries=int(c['mutable'].sum())
            elif c['kind']=='mesh_weight':entries=int(c['support'].sum())
            else:entries=value.numel()
            ideal,geometry=_ideal_dimension(value,c)
            fields.append({'name':name,'path':list(paths[(address,name)]),'shape':list(value.shape),
                           'dtype':str(value.dtype),'dense_elements':value.numel(),
                           'eligible_elements_upper_bound':entries,'ideal_constraint_dimension':ideal,'ideal_geometry':geometry})
        if address.startswith('cortex/'):
            i=int(address.split('/')[1]);label=core.moe_cortex.columns[i].zcfg.name
            key=next((k for k in PROFILES if label.endswith(k)),None)
            p=PROFILES[key] if key else ('unclassified actual zone','requires profiling','independent zone coverage')
            methods=['captured_native_drive_fit','grouped_recurrent_bptt_with_constraints']
        elif address=='mesh':
            i=None;label='native mesh';p=('transport and temporal sequence','captured physical trajectories from profiled corpora','native event grounding, directional credit and recurrence')
            methods=['masked_recurrent_bptt','joint_grouped_bptt']
        else:
            i=None;label='native SLL';p=('content and EOS decoding','native text captures; explicit acceptable responses','raw free generation, paired feature ceiling, EOS and retention')
            methods=['frozen_native_feature_fit','external_projector_fit','grouped_joint_bptt']
        rows.append({'slot_id':address,'kind':kinds[address],'zone_index':i,'native_label':label,
                     'profile':p[0],'data_track':p[1],'holdout_track':p[2],'candidate_methods':methods,
                     'fields':fields,'eligible_elements_upper_bound':sum(f['eligible_elements_upper_bound'] for f in fields),
                     'dense_elements':sum(f['dense_elements'] for f in fields),
                     'ideal_constraint_dimension_sum':sum(f['ideal_constraint_dimension'] for f in fields),
                     'adapter_status':'CHECKED_FIXED_SHAPE_STAGE_ONLY'})
    result={'status':'NATIVE_OWNER_INVENTORY_NOT_CAPABILITY','scope':'fixed Flat adapter owners only',
            'seed':core.seed,'runtime_source_sha256':runtime_source_sha256(),
            'topology':[core.moe_cortex.n_columns,core.moe_cortex.neurons_per_column],
            'slot_count':len(rows),'slots':rows,'dense_elements':sum(r['dense_elements'] for r in rows),
            'eligible_elements_upper_bound':sum(r['eligible_elements_upper_bound'] for r in rows),
            'ideal_constraint_dimension_sum':sum(r['ideal_constraint_dimension_sum'] for r in rows),
            'potential_shared_storage_groups':_potential_shared_storage(flat),
            'ideal_geometry_not_effective_rank':True,
            'missing_or_frozen_adapters':[{'area':a,'status':s} for a,s in NON_ADAPTERS],
            'owner_weights_sha256':data_sha256(owners),
            'effective_degrees_of_freedom_measured':False,'whole_organism_count_claimed':False,
            'assimilation_claimed':False,'release_permitted':False}
    result['inventory_sha256']=data_sha256(result)
    return result
