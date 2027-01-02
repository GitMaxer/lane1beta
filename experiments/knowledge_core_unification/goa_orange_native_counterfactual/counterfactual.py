"""N2: actual tiny Flat source-only physical counterfactual; no semantic target.

This isolated study uses the stock NKB role transport plus an explicitly marked
bounded-downward dose-match control, not a production GOA mechanism. The role
sources are acquired actual native observations and h64 fields come from native
source tokens, not arbitrary answer-class geometry. All read interventions
execute inside native strict rollback, no extra physical ticks per arm.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from dataclasses import asdict
from hashlib import sha256
from itertools import combinations
import json, random
from pathlib import Path
from time import perf_counter_ns
import tempfile

import numpy as np
import torch

from ziwago.app.data import TokenizedDialogPair
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout,ROLES,unit
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
from ziwago.memory import native_knowledge_port as port
from ziwago.memory.native_role_resonance import RoleWindow
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from experiments.multidimensional_knowledge.hmt14_predictive_horizon import fixture
from experiments.knowledge_core_unification.decoupled_hdc_zap.native import Trace,digest,scoped_native_readout
from experiments.knowledge_core_unification.decoupled_hdc_zap.native_audit import _check_trace
from experiments.knowledge_core_unification.goa_orange_native.role_bridge import prepare_native_read,open_native_read
from experiments.knowledge_core_unification.goa_orange_reading.reading import LocalReadingSession
from experiments.knowledge_core_unification.goa_orange_integration.native_selection import select_native_roles

SEEDS=(13031,13037,13041)
SOURCES=((0,2,4),(1,3,5),(6,7,0))  # input tokens only, no class/target codebook
ACTIVE=('matched_source','all_wrong_source','relation_source_substitution')
G05_BASE='00ed3dd04f1d9cf0c83ca91e8f2dcac43918a212'
ROLE_RTOL=1e-4
ROLE_ATOL=1e-7
DOSE_FRACTION=.8


def _prompt(key):return ''.join(chr(97+i) for i in key)


def _array(value):return value.detach().cpu().contiguous().numpy().copy()


def _pin_rng():
    n=np.random.get_state()
    return (sha256(torch.random.get_rng_state().numpy().tobytes()).hexdigest(),
            sha256(repr(random.getstate()).encode()).hexdigest(),
            sha256(n[1].tobytes()+repr((n[0],*n[2:])).encode()).hexdigest())


def source_code(core,layout,key):
    fields=[_array(core.get_vec64(t))[sl] for t,sl in zip(key,layout.slices[:3],strict=True)]
    return HarmonicCode.from_fields(layout,fields)


def acquire_sources(core,bank):
    records=[]
    for i,key in enumerate(SOURCES):
        h=source_code(core,bank.layout,key);t=int(core.chemistry.tick)
        # Identity reconstruction of the actual observation, not an arbitrary
        # label. No lexical quality claim follows from this acquisition lesson.
        pair=TokenizedDialogPair('goa-n2-identity-source',list(key),list(key))
        with core.native_knowledge_session(bank,h,mode='observe',budget=2) as session:
            stats=core.train_wave_with_neuromodulator_reward([pair],wave_idx=i+1,
                training_modules=('spiking','hippocampus','dendritic'),query_preparation_mode='native')
        updates=int(stats.get('spiking_token_updates',0))
        status=session.learn_observed(f'actual-{i}') if updates else 'native_no_update'
        p=next((x for x in bank.pages if x.key==f'actual-{i}'),None)
        ticks=int(core.chemistry.tick)-t
        records.append(dict(index=i,input=key,input_text=_prompt(key),source=h.fingerprint,
                            native_updates=updates,status=status,ticks=ticks,zone=p.zone if p else None,
                            event=p.event if p else None,page_sha=p.fingerprint if p else None))
    return records


def qualified_pair(bank):
    # Preassigned identity order; no response, trace, or loss enters selection.
    for p,q in combinations(bank.pages,2):
        if p.zone==q.zone and all(not np.array_equal(a,b) for a,b in zip(p.code.fields,q.code.fields,strict=True)):
            return p,q
    return None


def prepare_roles(adapter,page,other,key):
    """Use published G05 same-bank selection for the source-matched arm only.

    Controls deliberately choose live alternative addresses, with distinct source
    identity. The measured source query is supplied as typed native h64; this
    does not establish autonomous role parsing. All actual ZAP authority comes
    from the existing current physiology/plan, no zone force or truth grant.
    """
    owner=adapter.owner;bank=adapter.bank;before=bank.fingerprint();native_before=capture_native_checkpoint(owner)
    code=source_code(owner,bank.layout,key)
    if code.fingerprint!=page.code.fingerprint:raise ValueError('query source differs from acquired page')
    chem=owner.chemistry
    energy=np.clip(_array(chem.zone_atp*(1-chem.zone_ado)),0.,1.)
    rec=[]
    for z in range(bank.zones):
        v=getattr(owner.moe_cortex,'_last_col_spikes',{}).get(z)
        rec.append(float((v!=0).float().mean()) if v is not None and v.numel() else 0.)
    c=tuple(float(np.clip(getattr(chem.s,k,0.)/2.,0.,1.)) for k in ('ach','ne','da','ht'))
    activation=bank.plan(code,energy,rec,c,bank.zones,adaptive=False)
    reading=LocalReadingSession(bank)
    results=tuple(reading.read(code,activation,active=(i,),threshold=.2,limit=2) for i in range(len(ROLES)))
    selection=select_native_roles(adapter,reading,results,min_gap=.05)
    report=dict(status=selection.status,sources=selection.sources,margins=selection.margins,
                qualification_calls=selection.qualification_calls,execution_permitted=selection.execution_permitted,
                query_sha=code.fingerprint,zap_zones=list(activation.zones),zap_weights=list(activation.weights),
                read_counts=[asdict(r.counts) for r in results],
                ranks=[[dict(source=h.source,rank=h.rank) for h in r.hits] for r in results])
    assert bank.fingerprint()==before and capture_native_checkpoint(owner)==native_before
    if selection.prepared is None:return None,report
    if tuple(p.key for p in selection.prepared.role_pins)!=(page.key,)*3:
        report['status']='source_identity_mismatch';return None,report
    refs={'all_wrong_source':tuple(adapter.view.address(other.key,r) for r in ROLES),
          'relation_source_substitution':(adapter.view.address(page.key,'object'),adapter.view.address(other.key,'relation'),adapter.view.address(page.key,'context'))}
    controls={k:prepare_native_read(adapter,v,atlas_digest=sha256(k.encode()).hexdigest()) for k,v in refs.items()}
    assert bank.fingerprint()==before and capture_native_checkpoint(owner)==native_before
    return {'matched_source':selection.prepared,**controls},report


@contextmanager
def observed_physics(owner):
    """Owner-local read-only actual module observations, inside rollback."""
    columns=[];frames=[]
    with ExitStack() as stack:
        for z,col in enumerate(owner.moe_cortex.columns):
            old=col.step;had='step' in col.__dict__;previous=col.__dict__.get('step')
            def wrap(*a,_old=old,_z=z,_col=col,**kw):
                out=_old(*a,**kw)
                columns.append(dict(tick=int(owner.chemistry.tick),cortical_tick=int(owner.moe_cortex.global_clock_tick),zone=_z,
                    branch_act=_array(_col.dendrite._last_branch_act),branch_v=_array(_col.dendrite.branch_v),
                    vd=_array(_col.pyr.v_d),vs=_array(_col.pyr.v_s),spikes=_array(out.s)))
                return out
            setattr(col,'step',wrap)
            stack.callback(setattr,col,'step',previous) if had else stack.callback(delattr,col,'step')
        old=owner._language_token_components
        had='_language_token_components' in owner.__dict__;previous=owner.__dict__.get('_language_token_components')
        def native_components(q,prefix,pos,*a,**kw):
            out=old(q,prefix,pos,*a,**kw)
            for f in out[1].zone_event_frames:
                frames.append(dict(position=int(pos),tick=int(f.tick_id),active=list(map(int,f.active_zone_ids)),
                    mesh=_array(f.mesh_activity),spikes=_array(f.spikes_by_zone),
                    tags=None if f.mesh_final_source is None else _array(f.mesh_final_source)))
            return out
        setattr(owner,'_language_token_components',native_components)
        stack.callback(setattr,owner,'_language_token_components',previous) if had else stack.callback(delattr,owner,'_language_token_components')
        yield columns,frames


def free_read(owner,key):
    before=capture_native_checkpoint(owner);rng=_pin_rng();trace=Trace.empty();t=perf_counter_ns()
    with scoped_native_readout(owner,None,trace,enabled=False,disposable=True):
        with owner.evaluation_context(strict_content=True):
            with observed_physics(owner) as (cols,frames):
                q0=owner.compute_stimulus_vec64(list(key))
                q,poles,_=owner._prepare_language_query(_prompt(key),q0,fast=True,hippocampal_learning_override=False)
                q=owner._decoder_query(q,poles)
                ids,support,finish=owner._synthesize_single_beam_from_weights_only(q,torch.zeros_like(q),(0,0),
                    max_tokens=3,use_ngrams=False)
                ticks=int(owner.chemistry.tick)-before.tick
                out=dict(input_sha=digest(q0),ca3_sha=digest(q),tokens=list(map(int,ids)),decoded=owner.decode_tokens(ids),
                         finish=finish,ticks=ticks,columns=cols,frames=frames,ca3_history=trace.ca3,
                         queries=trace.queries,physical=trace.physical)
    assert capture_native_checkpoint(owner)==before and _pin_rng()==rng,'native rollback changed fixed parent'
    _check_trace(trace)
    out.update(elapsed_ns=perf_counter_ns()-t,rollback=True)
    return out


def dose_target(caps):
    """Declared matched control: no slot created; cap from all natural arms."""
    if len(caps)!=len(ACTIVE):raise ValueError('three active dose ledgers required')
    if any(not np.isfinite(v) or v<0 for c in caps for v in c.values()):raise ValueError('invalid measured cap')
    common=set(caps[0]).intersection(*map(set,caps[1:]))
    return {k:DOSE_FRACTION*min(c[k] for c in caps) for k in sorted(common) if min(c[k] for c in caps)>0}


def _dose_bound(x,y,cap,requested,direction):
    # Use the stock feasible output unless a downward change was explicitly
    # requested. Never increase a physiological cap or inject missing lanes.
    if not np.isfinite([cap,requested]).all() or min(cap,requested)<0:raise ValueError('dose bounds')
    applied=min(cap,requested)
    if applied==cap:return y,applied
    if applied==0:return x,0.
    return x+direction*applied,applied


@contextmanager
def capture_doses(owner,targets=None):
    """Explicit detached control on the current stock RoleWindow only.

    Capture/check the original cap and geometry first. A matched control can
    reduce its already-admitted pulse, never add or move one or call readout.
    Both settings keep the exact role receipt and actual physical tick.
    """
    original=port.Window;rows=[]
    def factory(session,q,position):
        win=original(session,q,position)
        if not isinstance(win,RoleWindow) or session.owner is not owner:return win
        afferent=win.afferent
        def tracked(z,x,tick):
            n=len(win.delivered);y=afferent(z,x,tick)
            if len(win.delivered)==n:return y
            d=win.delivered[-1];cap=float(d['dose']);key=(int(position),int(tick),int(z),d['kind'])
            target=cap if targets is None else float(targets.get(key,0.))
            if target<cap:
                group=win.by_zone[z];lane=group[(tick-win.start-1+5*win.position+3*z)%len(group)]
                direction=torch.as_tensor(np.array(unit(lane.values),copy=True),device=x.device,dtype=x.dtype).reshape_as(x)
                y,applied=_dose_bound(x,y,cap,target,direction)
                d['dose']=applied;d['afferent']=port._hash_tensor(y)
            applied=float(d['dose'])
            rows.append(dict(key=key,cap=cap,target=target,applied=applied,
                             actual_norm=float((y.double()-x.double()).norm()),base=d['base'],afferent=d['afferent'],
                             record=d['record'],geometry=d['geometry'],shortfall=max(0.,target-applied)))
            return y
        win.afferent=tracked
        return win
    try:
        port.Window=factory;yield rows
    finally:port.Window=original


def bridge_read(adapter,prepared,key,*,observe=False,targets=None):
    # Static C control, same budget and gain, no source-conditional ZAP ranking.
    with open_native_read(adapter,prepared,mode='observe' if observe else 'C',budget=2) as receipt:
        with capture_doses(adapter.owner,targets) as doses:
            out=free_read(adapter.owner,key)
    assert len(receipt)==1
    r=receipt[0]
    actual=[(w.position,e.tick,e.role.zone,e.role.role,e.role.key,e.role.lane_sha,e.dose)
            for w in r.windows for e in w.exposures]
    expected=[(*d['key'],d['record'],d['geometry'],d['applied']) for d in doses]
    assert actual==expected,'dose diagnostic mismatched native bridge receipt'
    out.update(receipt=json.loads(r.wire()),doses=doses,effective_joins=r.count_effective_joins,operator_calls=r.operator_calls)
    return out


def _dose_map(rows):
    out={tuple(x['key']):x for x in rows}
    if len(out)!=len(rows):raise ValueError('duplicate actual dose slot')
    return out


def dose_parity(a,b,targets=None):
    aa={k:d for k,d in _dose_map(a).items() if d['applied']>0};bb={k:d for k,d in _dose_map(b).items() if d['applied']>0}
    common=aa.keys()&bb.keys();key_exact=aa.keys()==bb.keys();n_req=0;n_actual=0;n_base=0
    for k in common:
        x,y=aa[k],bb[k]
        n_req+=abs(x['applied']-y['applied'])<=1e-10
        n_actual+=abs(x['actual_norm']-y['actual_norm'])<=max(ROLE_ATOL,ROLE_RTOL*max(x['actual_norm'],y['actual_norm']))
        n_base+=x['base']==y['base']
    no_shortfall=all(x['shortfall']<=1e-10 for x in [*a,*b])
    target_exact=targets is None or set(targets)==aa.keys()==bb.keys()
    complete=bool(common and key_exact and target_exact and n_req==len(common)==n_actual and no_shortfall)
    return dict(a_positive=len(aa),b_positive=len(bb),common=len(common),same_slots=key_exact,
                requested_matched=int(n_req),actual_matched=int(n_actual),same_base=int(n_base),
                no_shortfall=no_shortfall,target_slots_exact=target_exact,complete=complete,
                actual_total_a=sum(x['actual_norm'] for x in aa.values()),actual_total_b=sum(x['actual_norm'] for x in bb.values()))


def _physical_delta(a,b,fields,ids):
    ar={tuple(row[k] for k in ids):row for row in a};br={tuple(row[k] for k in ids):row for row in b}
    if len(ar)!=len(a) or len(br)!=len(b):raise ValueError('duplicate actual column/frame clock')
    common=sorted(ar.keys()&br.keys());stats={}
    for f in fields:
        differences=[];rows=0;ss=0.;n=0;first=None
        for k in common:
            v,w=ar[k][f],br[k][f]
            if v is None or w is None:
                if v is not w: differences.append(k)
                continue
            if v.shape!=w.shape:raise RuntimeError('same native role/frame changed shape')
            delta=v.astype(np.float64)-w.astype(np.float64);ss+=float(np.sum(delta*delta));n+=delta.size;rows+=1
            if not np.array_equal(v,w):differences.append(k)
        if differences:first=differences[0]
        stats[f]=dict(compared=rows,changed=len(differences),first=first,rms=(ss/n)**.5 if n else None)
    return dict(a_rows=len(ar),b_rows=len(br),common=len(common),same_keys=ar.keys()==br.keys(),fields=stats)


def _public_rows(rows):
    # Detailed exact digests + norms/counts, no large duplicated arrays.
    out=[]
    for row in rows:
        r={}
        for k,v in row.items():
            if isinstance(v,np.ndarray):
                r[k]=dict(sha=digest(v),shape=list(v.shape),l2=float(np.linalg.norm(v.astype(np.float64))),nonzero=int(np.count_nonzero(v)))
            else:r[k]=v
        out.append(r)
    return out


def physical_compare(a,b):
    cols=_physical_delta(a['columns'],b['columns'],('branch_act','branch_v','vd','vs','spikes'),('tick','zone'))
    frames=_physical_delta(a['frames'],b['frames'],('mesh','spikes','tags'),('position','tick'))
    return dict(same_input=a['input_sha']==b['input_sha'],same_ca3=a['ca3_sha']==b['ca3_sha'],
                same_ca3_history=a['ca3_history']==b['ca3_history'],same_ticks=a['ticks']==b['ticks'],
                same_presented_inputs=[x['presented'] for x in a['physical']]==[x['presented'] for x in b['physical']],
                same_active_zones=[x['active'] for x in a['frames']]==[x['active'] for x in b['frames']],
                same_outcome=(a['tokens'],a['finish'])==(b['tokens'],b['finish']),columns=cols,frames=frames)


def first_changed_geometry(a,b):
    x={tuple(d['key']):d for d in a if d['applied']>0};y={tuple(d['key']):d for d in b if d['applied']>0}
    rows=sorted(x.keys()&y.keys());diff=[k for k in rows if x[k]['geometry']!=y[k]['geometry']]
    first=diff[0] if diff else None
    prior=[k for k in rows if first is not None and k[1]<first[1]]
    return dict(first=first,changed_geometry=len(diff),prior_pulses=len(prior),
                prior_afferent_exact=sum(x[k]['afferent']==y[k]['afferent'] for k in prior))


def run_panel(core,bank,adapter,prepared,key,protected_key,name):
    before=capture_native_checkpoint(core);weight=fixture.weight_sha(core);rng=_pin_rng();pin=bank.fingerprint()
    old0=free_read(core,protected_key)
    stock=free_read(core,key);observe=bridge_read(adapter,prepared['matched_source'],key,observe=True)
    no_change=physical_compare(stock,observe)
    assert all(no_change[k] for k in ('same_input','same_ca3','same_ca3_history','same_outcome','same_ticks','same_presented_inputs','same_active_zones'))
    assert all(no_change[k]['same_keys'] for k in ('columns','frames'))
    assert all(not x['changed'] for q in (no_change['columns'],no_change['frames']) for x in q['fields'].values())
    natural={k:bridge_read(adapter,prepared[k],key) for k in ACTIVE}
    targets=dose_target([{k:d['cap'] for k,d in _dose_map(natural[arm]['doses']).items()} for arm in ACTIVE])
    matched={k:bridge_read(adapter,prepared[k],key,targets=targets) for k in ACTIVE}
    old1=free_read(core,protected_key)
    prior=physical_compare(old0,old1)
    assert all(prior[k] for k in ('same_input','same_ca3','same_ca3_history','same_ticks','same_outcome','same_presented_inputs','same_active_zones'))
    assert all(prior[k]['same_keys'] for k in ('columns','frames'))
    assert all(not x['changed'] for q in (prior['columns'],prior['frames']) for x in q['fields'].values())
    assert capture_native_checkpoint(core)==before and fixture.weight_sha(core)==weight and bank.fingerprint()==pin and _pin_rng()==rng
    compare={}
    for stage,group in [('natural',natural),('matched',matched)]:
        base=group[ACTIVE[0]];compare[stage]={}
        for k,y in [('stock',stock),*[(k,group[k]) for k in ACTIVE[1:]]]:
            r=physical_compare(base,y)
            if k!='stock':
                r['dose_parity']=dose_parity(base['doses'],y['doses'],targets if stage=='matched' else None)
                r['geometry_change']=first_changed_geometry(base['doses'],y['doses'])
                first=r['geometry_change']['first']
                if first is not None:
                    r['prior_columns']=_physical_delta([x for x in base['columns'] if x['tick']<first[1]],
                                                       [x for x in y['columns'] if x['tick']<first[1]],
                                                       ('branch_act','branch_v','vd','vs','spikes'),('tick','zone'))
            compare[stage][k]=r
    arms={'stock':stock,'observe':observe,'old_before':old0,'old_after':old1,**{f'natural_{k}':v for k,v in natural.items()},**{f'matched_{k}':v for k,v in matched.items()}}
    cost=sum(x['ticks'] for x in arms.values())
    for v in arms.values():
        v['columns']=_public_rows(v['columns']);v['frames']=_public_rows(v['frames'])
    return dict(name=name,parent_tick=before.tick,parent_state=before.state['runtime_sha256'] if hasattr(before,'state') else repr(before),
                weight_sha=weight,bank_sha=pin,source_prompt=_prompt(key),protected_prompt=_prompt(protected_key),
                no_change=no_change,old_restoration=prior,old_positive_retention_qualified=False,
                matched_targets=[dict(key=k,dose=v) for k,v in targets.items()],compare=compare,arms=arms,physical_ticks=cost)


def warm_owner(core,bank):
    start=int(core.chemistry.tick);before=fixture.weight_sha(core);bank_pin=bank.fingerprint();spikes=0;ticks=0;mesh_tags=0
    for i in range(16):
        cue=core.compute_stimulus_vec64(list(SOURCES[i%len(SOURCES)]))
        out=core.life.present(core,cue,plastic_override=False,hippocampal_learning_override=False,dwell_min_ticks=4)
        frames=tuple(out.zone_event_frames);ticks+=len(frames)
        spikes+=sum(int(torch.count_nonzero(f.spikes_by_zone)) for f in frames)
        mesh_tags+=sum(int((f.mesh_final_source>=0).sum()) for f in frames if f.mesh_final_source is not None)
    assert int(core.chemistry.tick)-start==ticks and bank.fingerprint()==bank_pin
    return dict(ticks=ticks,spikes=spikes,local_mesh_tags=mesh_tags,tracked_weights_unchanged=fixture.weight_sha(core)==before,
                bank_unchanged=True)


def run_owner(seed,root):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    core=fixture.owner(seed,root)
    try:
        core.ba44_syntax_enabled=True;core.ba44_syntax_gain=float(core.ba44_syntax_bridge.SNN_SYNTAX_GAIN)
        core.life.cfg.ticks_per_token=4;core.life.cfg.language_full_window=True
        bank=NativeKnowledgeCore(2,Layout(),capacity=len(SOURCES));view=CoordinateView(core,bank)
        lessons=acquire_sources(core,bank);cost=sum(x['ticks'] for x in lessons)
        pair=qualified_pair(bank)
        if pair is None:return dict(seed=seed,status='no_same_zone_source_pair',lessons=lessons,physical_ticks=cost)
        p,q=pair;i,j=(int(x.key[-1]) for x in pair);key=SOURCES[i]
        protected=next(x for k,x in enumerate(SOURCES) if k not in (i,j))
        adapter=NKB2GeometryPort(core,bank,view)
        prepared,selection=prepare_roles(adapter,p,q,key)
        panels=[];qualification=[dict(name='cold_post_acquisition',**selection)]
        if prepared is not None:
            cold=run_panel(core,bank,adapter,prepared,key,protected,'cold_post_acquisition')
            cost+=cold['physical_ticks'];panels.append(cold)
        warm=warm_owner(core,bank);cost+=warm['ticks']
        if warm['tracked_weights_unchanged']:
            prepared,selection=prepare_roles(adapter,p,q,key)
            qualification.append(dict(name='warm_shared_parent',**selection))
            if prepared is not None:
                w=run_panel(core,bank,adapter,prepared,key,protected,'warm_shared_parent')
                panels.append(w);cost+=w['physical_ticks']
        return dict(seed=seed,status='complete' if panels else 'no_qualified_read_selection',lessons=lessons,
                    source_pair=(p.key,q.key),zone=p.zone,qualification=qualification,
                    warm=warm,panels=panels,physical_ticks=cost)
    finally:core.close()


def run(seeds=SEEDS):
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);(root/'vocab.json').write_text(json.dumps({chr(97+i):i for i in range(9)}));(root/'merges.txt').write_text('#version: 0.2\n')
        rows=[run_owner(seed,root) for seed in seeds]
    panels=[p for r in rows for p in r.get('panels',())]
    comparisons=[p['compare']['matched'][k] for p in panels for k in ACTIVE[1:]]
    equal=[x for x in comparisons if x['dose_parity']['complete'] and all(x[k] for k in ('same_input','same_ca3','same_ca3_history','same_presented_inputs','same_ticks'))]
    relation=[p['compare']['matched']['relation_source_substitution'] for p in panels]
    locality=[x for x in relation if x in equal and x.get('prior_columns') and x['prior_columns']['common']>0
              and all(not row['changed'] for row in x['prior_columns']['fields'].values())
              and x['geometry_change']['prior_pulses']>0
              and x['geometry_change']['prior_afferent_exact']==x['geometry_change']['prior_pulses']]
    selections=[x for r in rows for x in r.get('qualification',())]
    return dict(scope='actual tiny Flat physical counterfactual only; no semantic target/qualification',
                source_qualification_base=G05_BASE,seeds=list(seeds),torch=torch.__version__,
                rows=rows,summary=dict(owners=len(rows),completed=sum(r['status']=='complete' for r in rows),
                                      physically_acquired_pages=sum(x['status']=='acquired' for r in rows for x in r['lessons']),
                                      cold_panels=sum(p['name'].startswith('cold') for p in panels),warm_panels=sum(p['name'].startswith('warm') for p in panels),
                                      g05_qualified_selections=sum(x['status']=='candidate_only' for x in selections),
                                      g05_attempted_selections=len(selections),
                                      g05_role_field_reads=sum(c['roles_read'] for x in selections for c in x['read_counts']),
                                      g05_reader_page_authority_calls=sum(c['page_authority_reads'] for x in selections for c in x['read_counts']),
                                      g05_extra_qualification_calls=sum(x['qualification_calls'] for x in selections),
                                      matched_comparisons=len(comparisons),equal_dose_and_input=len(equal),
                                      changed_branch_v=sum(x['columns']['fields']['branch_v']['changed']>0 for x in equal),
                                      changed_mesh=sum(x['frames']['fields']['mesh']['changed']>0 for x in equal),
                                      changed_spikes=sum(x['frames']['fields']['spikes']['changed']>0 for x in equal),
                                      changed_response=sum(not x['same_outcome'] for x in equal),
                                      equal_dose_relation_prior_exact=len(locality),
                                      matched_positive_slots=sum(x['dose_parity']['common'] for x in equal),
                                      old_stock_exact=len(panels),stock_observe_exact=len(panels),
                                      no_mesh_event_arms=sum(x['finish']=='no_mesh_event' for p in panels for x in p['arms'].values()),
                                      arms=sum(len(p['arms']) for p in panels),physical_ticks=sum(r['physical_ticks'] for r in rows)))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS);a=p.parse_args()
    print(json.dumps(run([a.seed] if a.seed is not None else SEEDS),allow_nan=False))
