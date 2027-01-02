"""Prospective FIXTURE token -> genuine stock selected lane/Event -> U16 row.

Predeclared 3 fresh tiny stock owners and one second lesson on first owner.
Local observer wrappers only observe actual finish and actual acquire args,
return unchanged stock result. No attempted runtime/physics or GOA changes.
Ordinary stock teaching is permitted for this synthetic in-memory fixture;
GOA itself neither learns nor fires. No real-world semantic source claim.
"""
from dataclasses import replace
from hashlib import sha256
import json
import os,sys,random,importlib.util,unittest
from pathlib import Path
from unittest.mock import patch

SEEDS=(20261206,20261207,20261208)
LESSONS=(((1,3),(1,2,3,4,5,6,7)),((4,5),(6,7,2,3,4,1,5)))
MAX_TICKS=128

def _digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

@unittest.skipUnless(os.environ.get('GOA_RUN_STOCK_NATIVE')=='1','opt-in stock CPU runtime test; set GOA_RUN_STOCK_NATIVE=1')
class StockSourceCorrelationOptional(unittest.TestCase):
    def test_preissued_fixture_token_actual_chosen_lane_typed_preflight(self):
        if importlib.util.find_spec('torch') is None:self.skipTest('PyTorch CPU runtime unavailable')
        import torch,numpy as np
        fp=os.environ.get('GOA_STOCK_TEST_DIR')
        if fp is None:fp=next((str(p/'tests') for p in Path(__file__).resolve().parents if (p/'tests/test_v19_spiking_language.py').is_file()),None)
        if fp is None or not (Path(fp)/'test_v19_spiking_language.py').is_file():self.skipTest('stock tiny_core unavailable')
        if fp not in sys.path:sys.path.insert(0,fp)
        hkb_file=os.environ.get('HKB_CORE_FILE') or os.environ.get('GOA_HKB_ULTIMATE_CORE') or os.environ.get('GOA_HKB_CORE_PATH')
        if not hkb_file:self.skipTest('pinned external U16 required')
        self.assertEqual(sha256(Path(hkb_file).read_bytes()).hexdigest(),'68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998')
        spec=importlib.util.spec_from_file_location('goa_stock_source_correlation_hkb',hkb_file);hkb=importlib.util.module_from_spec(spec);sys.modules[spec.name]=hkb;spec.loader.exec_module(hkb)
        from test_v19_spiking_language import tiny_core
        from train_ziwago_v14_pure_synaptic_dialogue import TokenizedDialogPair
        from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout,ROLES
        from ziwago.memory.native_knowledge_coordinates import CoordinateView
        from ziwago.memory.native_role_resonance import role_session
        from ziwago.memory import native_knowledge_port as port
        from ziwago.organism.trainer_handoff import data_sha256
        from ziwago.organism.native_slot_bundle import export_native_bundle
        from .live_cut_guard import FIXTURE
        from .source_correlation import SourceReservation,SourceCommit,SourceCorrelationVerifier
        from .selected_acquisition_lane import SelectedAcquisition,SelectedLane,verify_selected_acquisition
        from .nested_reasoning import NestedBudget,nested_reason
        from .nested_handoff import resolve_envelope,NestedNativeGuard,NativeDAGInput,DAGSource
        from .source_association import ExternalAssociationAdapter,AssociationRow,AssociationBatch
        from .goa_native import NativeBinding
        from .proofs import Query
        from .extraction import ExtractionBudget
        torch.set_num_threads(1)
        results=[]
        for seed in SEEDS:
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            core=tiny_core();bank=NativeKnowledgeCore(2,Layout(),capacity=2)
            authority=object();clock=object();world=hkb.Map({'s0':'A','s1':'A','o0':'B','o1':'B'},(hkb.Role('p','A','B'),),())
            epoch=0
            for i,(prompt,answer) in enumerate(LESSONS if seed==SEEDS[0] else LESSONS[:1]):
                before_world=world
                target=(f'fixture-fact-{i}','ctx',f's{i}','p',f'o{i}',f'fixture-group-{seed}-{i}')
                # Independent synthetic semantic observation, declared before
                # any stock lesson, not extracted from h or Page naming.
                obs_receipt=_digest(('fixture-observation.v1',seed,i,target,tuple(prompt),tuple(answer)))
                token=_digest(('fixture-token.v1',seed,i,target[0]))
                v=sum((core.get_vec64(j) for j in prompt)).detach().cpu().numpy()
                cue=tuple(float(x) for x in v)
                source=HarmonicCode.from_fields(bank.layout,tuple(v[s] for s in bank.layout.slices[:3]))
                start=int(core.chemistry.tick);orig_bank_sha=bank.fingerprint();original_pages=tuple(bank.pages)
                epoch+=1
                reservation=SourceReservation(FIXTURE,authority,clock,core,bank,before_world,before_world.version,
                    before_world.scope_versions.get('ctx'),token,obs_receipt,target,source.fingerprint,epoch,start,bank.revision,orig_bank_sha)
                ledger={'reservation':reservation,'state':'reserved','token':token,'semantic_observation':target}
                records=[];captured=[];tick_calls=[];bad_frame=0
                real_finish=port.Window.finish
                real_tick=type(core.life).tick
                def observed_tick(life,owner,*a,**kw):
                    if owner is core:
                        if len(tick_calls)>=MAX_TICKS:raise RuntimeError('predeclared fixture physical tick cap')
                        tick_calls.append(int(owner.chemistry.tick))
                    return real_tick(life,owner,*a,**kw)
                def observed_finish(win,out):
                    # Read only actual live tick frames/delivery ledger; pin
                    # token at actual observation time, *before acquisition*.
                    nonlocal bad_frame
                    if win.session.owner is not core or win.session.core is not bank:
                        return real_finish(win,out)
                    old=len(win.session.events)
                    out0=real_finish(win,out)
                    frames=tuple(out.zone_event_frames)
                    for a,e in win.session.events[old:]:
                        ds=tuple(d for d in win.delivered if (d['tick'],d['zone'])==(e.tick,e.zone))
                        fs=tuple(f for f in frames if int(f.tick_id)==e.tick)
                        logs=tuple(f for f in win.frame_rows if f['tick']==e.tick)
                        if len(ds)!=1 or len(fs)!=1 or len(logs)!=1:
                            bad_frame+=1;continue
                        d=ds[0];f=fs[0];log=logs[0]
                        counts=(int((f.spikes_by_zone[e.zone]!=0).sum()),int((f.mesh_final_source==e.zone).sum()))
                        if f.chemistry is None or f.chemistry.tick_id!=f.tick_id:
                            bad_frame+=1;continue
                        atp,ado=(float(x) for x in f.chemistry.zone_state[e.zone,:2]);energy=float(np.clip(atp*(1-ado),0,1))
                        hashes=(port._hash_tensor(f.spikes_by_zone),port._hash_tensor(f.mesh_activity),port._hash_tensor(f.mesh_final_source))
                        if (counts!=(e.spikes,e.mesh_tags) or energy!=e.energy or hashes!=(log['spikes'],log['mesh'],log['final_source'])
                            or e.zone not in tuple(map(int,f.active_zone_ids))):
                            bad_frame+=1;continue
                        # Distinct exact record at observation time. No
                        # synthetic Event construction or lane reconstruction.
                        records.append((token,win.session,a,e,tuple(sorted(d.items())),hashes,counts,energy))
                    return out0
                with patch.object(type(core.life),'tick',observed_tick),patch.object(port.Window,'finish',observed_finish):
                    with core.native_knowledge_session(bank,source,mode='observe',budget=2) as session:
                        stats=core.train_wave_with_neuromodulator_reward([TokenizedDialogPair('diagnostic-fixture',list(prompt),list(answer),2.5)],wave_idx=i+1)
                # Record real stock selection at exact acquire entry before
                # commit; verify chosen event identity from live capture.
                real_acquire=NativeKnowledgeCore.acquire
                def observe_acquire(b,key,h,a,e,**kw):
                    if b is bank:
                        same=tuple(row for row in records if row[1] is session and row[2] is a and row[3] is e)
                        pre=(b.revision,b.fingerprint(),tuple(b.pages),int(core.chemistry.tick))
                        captured.append((token,key,h,a,e,same,pre))
                    return real_acquire(b,key,h,a,e,**kw)
                updates=int(stats.get('spiking_token_updates',0))
                with patch.object(NativeKnowledgeCore,'acquire',observe_acquire):
                    status=session.learn_observed(f'fixture-page-{i}') if updates else 'no_native_update'
                tick=int(core.chemistry.tick);ticks=tick-start
                self.assertLessEqual(len(tick_calls),MAX_TICKS);self.assertEqual(tick,core.moe_cortex.global_clock_tick)
                self.assertEqual(world,before_world)
                row=dict(seed=seed,lesson=i,ticks=ticks,actual_tick_calls=len(tick_calls),updates=updates,events=len(session.events),actual_frame_captures=len(records),
                         unmatched_frames=bad_frame,eligible=sum(e.spikes>0 and e.mesh_tags>0 and e.local_delivery for a,e in session.events),
                         bank_pages_before=len(original_pages),stock_status=status,preissued_token=True,fixture_only=True,
                         hkb_commit=False,correlation=False,typed_preflight=False,execution_permitted=False)
                results.append(row)
                if status!='acquired' or len(captured)!=1:
                    row['outcome']='no_genuine_selected_acquisition';continue
                token0,key,h,a,event,same,pre=captured[0]
                page=next(p for p in bank.pages if p.key==key)
                row.update(selected_tick=event.tick,selected_zone=event.zone,spikes=event.spikes,mesh=event.mesh_tags,
                           planned_stamp_match=(event.source==source.fingerprint),event_label=event.read_record,
                           event_key=event.key,stock_page_match=(page.event==event.key))
                if (len(same)!=1 or token0!=token or h is not source or pre[0]!=reservation.bank_revision or
                        pre[1]!=reservation.bank_sha or not (reservation.tick<event.tick<=pre[3]) or page.event!=event.key):
                    row['outcome']='exact_precommit_capture_mismatch';continue
                token1,session0,a0,e0,delivery,hashes,counts,energy=same[0]
                d=dict(delivery)
                self.assertIs(e0,event);self.assertEqual(token1,token)
                self.assertEqual(d['tick'],event.tick);self.assertEqual(d['zone'],event.zone)
                actual_old=None
                if d['record']!='source':
                    old=next((p for p in pre[2] if p.key==d['record']),None)
                    if old is None:
                        row['outcome']='actual_record_not_current_precommit_page';continue
                    actual_old=(old.key,old.revision,old.fingerprint,old.event,old.code.fingerprint)
                lane=SelectedLane(d['tick'],d['zone'],d['record'],d['kind'],d['tile'],d['geometry'],d['base'],d['afferent'],d['dose'],actual_old)
                observed_receipt=_digest(('fixture-original-capture.v1',token,event.key,delivery,hashes,counts,energy))
                epoch+=1
                selected=SelectedAcquisition(FIXTURE,authority,clock,core,bank,epoch,pre[0],pre[1],
                    not any(p.key=='source' for p in pre[2]),h.fingerprint,event,lane,hashes,counts,energy,page.key,page.revision,page.fingerprint,page.event,observed_receipt)
                ledger.update(state='captured',selection=selected,actual_capture=same[0],selected_object=event,page=page)
                row.update(actual_lane=lane.record,actual_kind=lane.kind,actual_tile=lane.tile,actual_dose=lane.dose,
                           original_capture_receipt=observed_receipt,old_page_selected=actual_old is not None,frame_counts_exact=True)
                def genuine_capture(selected_arg,page_arg,current_epoch,current_tick):
                    return (ledger['selection'] is selected_arg and ledger['page'] is page_arg and ledger['actual_capture'] is same[0] and
                        ledger['token']==token and ledger['actual_capture'][0]==token and ledger['actual_capture'][3] is event and
                        (current_epoch,current_tick)==(epoch,tick) and any(e is event for p,e in session.events) and
                        dict(ledger['actual_capture'][4])==d)
                try:
                    verify_selected_acquisition(receipt=selected,owner=core,bank=bank,page=page,event=event,
                        authority=authority,clock=clock,current_epoch=epoch,current_tick=tick,authenticate_capture=genuine_capture,allow_fixture=True)
                except ValueError as exc:
                    row['outcome']='selected_lane_refused';row['refusal']=str(exc)
                    self.assertIs(world,before_world)
                    continue
                # Only externally declared fixture commits actual HKB row,
                # strictly AFTER genuine capture verification. GOA never writes.
                f=hkb.Fact(*target)
                world=before_world.revise(add=(f,))
                self.assertIs(world.records[f.key],f);self.assertNotEqual(world.version,before_world.version)
                self.assertNotIn(f.key,before_world.records)
                row['hkb_commit']=True
                epoch+=1
                q=Query(f.subject,f.role);nb=NestedBudget();eb=ExtractionBudget(max_work_units=50000,max_lookups=100,max_role_checks=100,max_rows=100,max_nodes=100,max_edges=100,max_roles=32)
                result=nested_reason(world,q,(),owner=f'fixture-owner-{seed}',context='ctx',expected_generation=world.version,expected_scope_version=world.scope_versions['ctx'],budget=nb)
                def complete(w,r,l):return w is world and l==() and tuple(x.obj for x in w.lookup('ctx',f.subject,f.role))==tuple(x.object for x in r.values)==(f.obj,)
                opts=dict(cue64=cue,replay_budget=nb,verification_budget=eb,qualify_complete=complete)
                env=resolve_envelope(world,result,(),**opts);leaf,=env.leaves
                self.assertEqual(leaf.fact.id,f.key)
                commit=SourceCommit(reservation,selected,world,f,world.version,world.scope_versions['ctx'],env.law_digest,epoch,tick,
                    _digest(('fixture-source-commit.v1',token,obs_receipt,observed_receipt,world.version)),token,token)
                ledger.update(state='committed',commit=commit,world=world,committed_fact=f)
                cut=(world,epoch,tick)
                physical_pin=(bank.fingerprint(),data_sha256(core.export_runtime_state()),data_sha256(export_native_bundle(core)['weights']),
                                int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
                def unchanged():
                    self.assertEqual((bank.fingerprint(),data_sha256(core.export_runtime_state()),data_sha256(export_native_bundle(core)['weights']),
                                      int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick)),physical_pin)
                    self.assertIs(ledger['world'],world)
                def deny_tick(*a,**kw):raise AssertionError('GOA source verification/preflight attempted physical tick')
                def verifier(**kw):
                    settings=dict(authority=authority,clock=clock,owner=core,bank=bank,
                        read_reservation=lambda t:ledger['reservation'] if t==token else None,
                        read_commit=lambda t:ledger['commit'] if t==token else None,
                        authenticate_reservation=lambda r:r is reservation and ledger['state']=='committed' and ledger['semantic_observation']==r.expected_fact,
                        authenticate_capture=lambda r,s,p,t,e,n:r is reservation and t==token and genuine_capture(s,p,e,n),
                        authenticate_commit=lambda c,p,w,law:c is commit and p==leaf.fact and w is world and law==env.law_digest and ledger['committed_fact'] is f,
                        current_cut=lambda:cut,allow_fixture=True)
                    settings.update(kw);return SourceCorrelationVerifier(**settings)
                vc=dict(reservation=reservation,commit=commit,expected_fact=leaf.fact,world=world,page=page,event=event,law_digest=env.law_digest)
                with patch.object(type(core.life),'tick',deny_tick):
                    negatives=(
                        ('wrong-owner',{},dict(owner=object())),
                        ('same-digest-foreign-map',dict(world=hkb.Map(dict(world.entities),world.roles,world.facts)),{}),
                        ('wrong-source',dict(expected_fact=replace(leaf.fact,source='wrong-source')),{}),
                        ('stale-cut',{},dict(current_cut=lambda:(world,epoch-2,tick))),
                        ('copy-event',dict(event=replace(event)),{}),
                        ('wrong-token',dict(commit=replace(commit,acquisition_token='a'*64)),{}),
                        ('fake-old-lane-new-stamp',dict(commit=replace(commit,selected=replace(selected,lane=replace(lane,record='old-page')))),{}),
                        ('fixture-as-live',{},dict(allow_fixture=False)),
                    )
                    refusals=[]
                    for label,kwargs,settings in negatives:
                        vv=vc|kwargs
                        with self.assertRaises(ValueError):verifier(**settings).verify(**vv)
                        refusals.append(label)
                    vv=verifier();corr=vv.verify(**vc)
                    ledger.update(state='published_fixture',correlation=corr)
                    row['correlation']=True
                    self.assertFalse(corr.production_association_permitted or corr.execution_permitted or corr.write_permitted)
                    with self.assertRaises(ValueError):vv.verify(**vc)
                    refusals.append('same-verifier-replay')
                    with self.assertRaises(ValueError):verifier().verify(**vc)
                    refusals.append('cross-verifier-external-spend')
                    # Independently supplied fixture acquisition association
                    # from original selected token + actual current Fact.
                    view=CoordinateView(core,bank)
                    lease=view.compose(*(view.address(page.key,r) for r in ROLES))
                    with role_session(core,bank,view=view,lease=lease,mode='observe',budget=2,record_dendrites=False):
                        with port.knowledge_window(core,core.get_vec64(prompt[0]),0) as pending:plan=pending.plan
                    if page.zone not in plan.zones:
                        row['outcome']='native_role_deferred';row['refusals']=refusals
                        unchanged();continue
                    binding=NativeBinding(leaf.fact,page.key,page.revision,page.fingerprint,page.event,page.zone,
                        tuple((r,0) for r in ROLES),plan.weights[plan.zones.index(page.zone)])
                    item=NativeDAGInput(leaf.node,leaf.ordinal,binding,lease,plan)
                    addresses=tuple((a.key,a.role,a.revision,a.page_sha,a.event,a.field_sha) for a in lease.addresses)
                    src=DAGSource(leaf.fact.id,leaf.independence_group,commit.source_receipt,lease.h.fingerprint,addresses,
                        plan.zones,plan.weights,plan.energy,lease.lineage,lease.context_epoch)
                    ar=AssociationRow(leaf.node,leaf.ordinal,leaf.fact,src,event,observed_receipt,selected)
                    batch=AssociationBatch(FIXTURE,authority,clock,world,core,bank,epoch,tick,tick,bank.revision,
                        env.snapshot,env.seal,env.law_digest,(ar,))
                    def assoc_auth(b,r,p):
                        return (b is batch and r is ar and p is page and ledger['state']=='published_fixture' and ledger['correlation'] is corr and
                                corr.fact==r.fact and corr.event_key==event.key and corr.observed_receipt==r.observed_event_receipt and
                                world.records[f.key] is f and corr.token==token and commit.world is world)
                    assoc=ExternalAssociationAdapter(read_batch=lambda:batch,authenticate_acquisition=assoc_auth,
                        authority=authority,clock=clock,owner=core,bank=bank,allow_fixture=True,authenticate_selected=genuine_capture)
                    guard=NestedNativeGuard(capture_current=assoc.bind_capture(world,env,(item,)),
                        authority=authority,clock=clock,owner=core,bank=bank,view=view,allow_fixture=True)
                    admitted=guard.consume(guard.issue(world,result,(),(item,),**opts))
                    row['typed_preflight']=True;row['role_lanes']=len(admitted.steps[0].routes)
                    self.assertFalse(admitted.execution_permitted or admitted.write_permitted)
                    self.assertEqual(tuple(l.kind for l in admitted.steps[0].routes),ROLES)
                    self.assertTrue(all(l.page_event==event.key and l.fact==leaf.fact for l in admitted.steps[0].routes))
                    row['refusals']=refusals;row['outcome']='fixture_source_correlated_typed_preflight'
                    unchanged()
                row['preflight_physical_ticks']=0
        print('GOA_STOCK_SOURCE_CORRELATION',json.dumps(results,sort_keys=True))
        self.assertEqual(len(results),4)
        self.assertTrue(any(r['typed_preflight'] for r in results),'no genuine selected source fallback could qualify; preserve denominator')
        self.assertTrue(all(r['actual_tick_calls']<=MAX_TICKS for r in results))
