"""Three independent seeded existing HMT14 tiny fixtures: prospective two-source transfer.

Acquire independently with original stock observe/learn API; capture actual
selected lane before acquisition, external fixture commits only afterwards.
No re-pinning historical commit after Map revision; current external fixture
requalification separately rechecks immutable original token, physical record,
current exact Fact/Page, owner/cut and selected lane. No GOA physics.
"""
from dataclasses import replace
from hashlib import sha256
import json,os,sys,random,importlib.util,unittest
from pathlib import Path
from unittest.mock import patch

SEEDS=(20261211,20261217,20261223)
LESSONS=(((1,3),(1,2,3,4,5,6,7)),((4,5),(6,7,2,3,4,1,5)))
MAX_TICKS=128

def dg(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

@unittest.skipUnless(os.environ.get('GOA_RUN_STOCK_NATIVE')=='1','opt-in stock CPU runtime test; set GOA_RUN_STOCK_NATIVE=1')
class StockSeededMultiSourceCorrelationOptional(unittest.TestCase):
    def test_all_seeded_existing_owners(self):
        import tempfile
        attempts=[];unexpected=[]
        for seed in SEEDS:
            with tempfile.TemporaryDirectory(prefix='goa-seeded-fixture-') as td:
                root=Path(td)
                # Existing HMT14/decoupled-HDC fixture input assets exactly:
                # 9 synthetic a..i tokens, no merges, shared VSA seed42.
                (root/'vocab.json').write_text(json.dumps({chr(97+i):i for i in range(9)}))
                (root/'merges.txt').write_text('#version: 0.2\n')
                self._initial={'seed':seed};self._metrics=[]
                try:
                    result=self.run_one(seed,root)
                    attempts.append(result)
                except unittest.SkipTest:
                    raise
                except Exception as exc:
                    unexpected.append((seed,type(exc).__name__,str(exc)))
                    blocked=list(self._metrics)
                    for i in range(len(blocked),2):
                        blocked.append(dict(seed=seed,lesson=i,outcome='blocked_by_error',ticks=0,actual_tick_calls=0,
                                            events=0,actual_frame_captures=0,hkb_commit=False,correlation=False,source_fallback=False))
                    attempts.append(dict(self._initial,status='unexpected_failure',error=type(exc).__name__+': '+str(exc),lessons=blocked))
        print('GOA_STOCK_SEEDED_PANEL',json.dumps(attempts,sort_keys=True))
        self.assertEqual(len(attempts),3)
        self.assertFalse(unexpected,'unexpected errors retained; no seed substitution')
        self.assertEqual(len({r['initial_fixture_weight_sha'] for r in attempts}),3,
                         'actual initial fixture weight payload must differ across seed')
        self.assertEqual(len({r['initial_native_weights_sha'] for r in attempts}),3,
                         'actual initial full native weight bytes must differ across seed')
        self.assertTrue(all(len(r['lessons'])==2 for r in attempts))

    def run_one(self,SEED,root):
        if importlib.util.find_spec('torch') is None:self.skipTest('PyTorch CPU runtime unavailable')
        import torch,numpy as np
        fp=os.environ.get('GOA_STOCK_TEST_DIR')
        if fp is None:fp=next((str(p/'tests') for p in Path(__file__).resolve().parents if (p/'tests/test_v19_spiking_language.py').is_file()),None)
        if fp is None or not (Path(fp)/'test_v19_spiking_language.py').is_file():self.skipTest('stock tiny_core unavailable')
        if fp not in sys.path:sys.path.insert(0,fp)
        hf=os.environ.get('HKB_CORE_FILE') or os.environ.get('GOA_HKB_ULTIMATE_CORE') or os.environ.get('GOA_HKB_CORE_PATH')
        if not hf:self.skipTest('pinned external U16 required')
        self.assertEqual(sha256(Path(hf).read_bytes()).hexdigest(),'68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998')
        sp=importlib.util.spec_from_file_location('goa_stock_multi_corr_hkb',hf);hkb=importlib.util.module_from_spec(sp);sys.modules[sp.name]=hkb;sp.loader.exec_module(hkb)
        from experiments.multidimensional_knowledge.hmt14_predictive_horizon import fixture as seeded_fixture
        from train_ziwago_v14_pure_synaptic_dialogue import TokenizedDialogPair
        from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout,ROLES,digest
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
        from .goa_native import NativeBinding,cue_bytes
        from .proofs import Query
        from .extraction import ExtractionBudget
        random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.set_num_threads(1)
        core=seeded_fixture.owner(SEED,root);bank=NativeKnowledgeCore(2,Layout(),capacity=2)
        initial=dict(seed=SEED,fixture_kind='existing_hmt14_owner',initial_fixture_weight_sha=seeded_fixture.weight_sha(core),
                     initial_native_weights_sha=data_sha256(export_native_bundle(core)['weights']),
                     initial_cortical_payload_sha=data_sha256(core.moe_cortex.export_state_dict()),
                     ticks_per_token=core.life.cfg.ticks_per_token,owner_seed=core.seed,initial_tick=int(core.chemistry.tick))
        self._initial=initial
        print('GOA_STOCK_SEEDED_INITIAL',json.dumps(initial,sort_keys=True),flush=True)
        self.assertEqual(core.seed,SEED)
        self.assertEqual(core.life.cfg.ticks_per_token,1)
        authority=object();clock=object();world=hkb.Map({'a':'A','b':'B','c':'C'},tuple(hkb.Role(*r) for r in (('p','A','B'),('q','B','C'),('h','A','B'),('t','A','C'))),())
        epoch=0;ledger=[];metrics=[];self._metrics=metrics;view=CoordinateView(core,bank)
        targets=(('f0','ctx','a','p','b','physical-fixture-group-0'),('f1','ctx','b','q','c','physical-fixture-group-1'))
        nb=NestedBudget();eb=ExtractionBudget(max_work_units=50000,max_lookups=100,max_role_checks=100,max_rows=100,max_nodes=100,max_edges=100,max_roles=32)
        old_lease=None;first_cue=None
        def current_cut():return (world,epoch,int(core.chemistry.tick))
        def verify_capture(entry,s,p,e,t):
            capture=entry['capture']
            return (s is entry['selected'] and p is entry['page'] and capture[0]==entry['reservation'].token
                    and capture[1] is entry['session'] and capture[3] is s.event and s.event is entry['event']
                    and any(ee is s.event and aa is capture[2] for aa,ee in entry['session'].events)
                    and (e,t)==current_cut()[1:] and p in bank.pages
                    and (p.key,p.revision,p.fingerprint,p.event)==(s.page_key,s.page_revision,s.page_sha,s.page_event))
        def make_verifier(entry,**kw):
            r=entry['reservation'];c=entry['commit'];p=entry['factpin'];token=r.token
            opts=dict(authority=authority,clock=clock,owner=core,bank=bank,
                read_reservation=lambda t:r if t==token else None,read_commit=lambda t:c if t==token else None,
                authenticate_reservation=lambda o:o is r and entry['state']=='committed',
                authenticate_capture=lambda rr,s,page,tt,e,t:rr is r and tt==token and verify_capture(entry,s,page,e,t),
                authenticate_commit=lambda cc,ff,ww,law:cc is c and ff==p and ww is c.world and law==c.law_digest and c.fact is ww.records.get(ff.id),
                current_cut=current_cut,allow_fixture=True)
            opts.update(kw);return SourceCorrelationVerifier(**opts)
        def correlation_args(entry):
            c=entry['commit'];return dict(reservation=entry['reservation'],commit=c,expected_fact=entry['factpin'],
                world=c.world,page=entry['page'],event=entry['event'],law_digest=c.law_digest)
        for i,((prompt,answer),target) in enumerate(zip(LESSONS,targets)):
            before=world
            v=sum((core.get_vec64(j) for j in prompt)).detach().cpu().numpy()
            raw=np.ascontiguousarray(v,dtype='<f4')
            # Same original stock input construction/actual source object as
            # baseline. Only detached GOA input uses actual existing stock
            # canonical code, not raw unbounded two-token projection sum.
            source=HarmonicCode.from_fields(bank.layout,tuple(v[s] for s in bank.layout.slices[:3]))
            canonical=np.ascontiguousarray(np.concatenate(source.fields),dtype='<f4')
            cue=tuple(float(x) for x in canonical)
            self.assertEqual(digest(canonical),source.fingerprint)
            self.assertEqual(np.asarray(cue,dtype='<f4').tobytes(),canonical.tobytes())
            cue_bytes(cue)
            cue_pin=dict(raw_cue_sha=digest(raw),raw_cue_range=(float(raw.min()),float(raw.max())),
                         raw_cue_within_goa_bound=bool(np.all(np.abs(raw)<=1)),
                         canonical_cue_sha=digest(canonical),canonical_cue_range=(float(canonical.min()),float(canonical.max())),
                         canonical_source_fingerprint=source.fingerprint,canonical_exact_stock=True)
            print('GOA_STOCK_SEEDED_CUE',json.dumps(dict(cue_pin,seed=SEED,lesson=i),sort_keys=True),flush=True)
            if i==0:first_cue=cue
            token=dg(('fixture-seeded-multi-token',SEED,i,target[0]))
            semantic_obs=dg(('fixture-observation',target,prompt,answer))
            epoch+=1;start=int(core.chemistry.tick)
            reserve=SourceReservation(FIXTURE,authority,clock,core,bank,before,before.version,before.scope_versions.get('ctx'),
                token,semantic_obs,target,source.fingerprint,epoch,start,bank.revision,bank.fingerprint())
            entry={'reservation':reserve,'state':'reserved','semantic':target};ledger.append(entry)
            records=[];seen_ticks=[];missing=[];selected_at_acquire=[]
            real_finish=port.Window.finish;real_tick=type(core.life).tick
            def observe_tick(life,owner,*a,**kw):
                if owner is core:
                    if len(seen_ticks)>=MAX_TICKS:raise RuntimeError('predeclared physical tick cap')
                    seen_ticks.append(int(owner.chemistry.tick))
                return real_tick(life,owner,*a,**kw)
            def observe_finish(win,out):
                if win.session.owner is not core or win.session.core is not bank:return real_finish(win,out)
                n=len(win.session.events);result=real_finish(win,out)
                for a,e in win.session.events[n:]:
                    rows=tuple(d for d in win.delivered if (d['tick'],d['zone'])==(e.tick,e.zone))
                    frames=tuple(f for f in out.zone_event_frames if f.tick_id==e.tick)
                    logs=tuple(f for f in win.frame_rows if f['tick']==e.tick)
                    if len(rows)!=1 or len(frames)!=1 or len(logs)!=1:
                        missing.append(e);continue
                    d,=rows;f,=frames;log,=logs
                    count=(int((f.spikes_by_zone[e.zone]!=0).sum()),int((f.mesh_final_source==e.zone).sum()))
                    hashes=tuple(port._hash_tensor(x) for x in (f.spikes_by_zone,f.mesh_activity,f.mesh_final_source))
                    if f.chemistry is None or f.chemistry.tick_id!=f.tick_id:
                        missing.append(e);continue
                    atp,ado=(float(x) for x in f.chemistry.zone_state[e.zone,:2]);energy=float(np.clip(atp*(1-ado),0,1))
                    if count!=(e.spikes,e.mesh_tags) or hashes!=(log['spikes'],log['mesh'],log['final_source']) or energy!=e.energy:
                        missing.append(e);continue
                    records.append((token,win.session,a,e,tuple(sorted(d.items())),hashes,count,energy))
                return result
            with patch.object(type(core.life),'tick',observe_tick),patch.object(port.Window,'finish',observe_finish):
                with core.native_knowledge_session(bank,source,mode='observe',budget=2) as session:
                    stats=core.train_wave_with_neuromodulator_reward([TokenizedDialogPair('diagnostic-fixture',list(prompt),list(answer),2.5)],wave_idx=i+1)
            real_acquire=NativeKnowledgeCore.acquire
            def observe_acquire(b,key,h,a,e,**kw):
                if b is bank:
                    matches=tuple(x for x in records if x[1] is session and x[2] is a and x[3] is e)
                    selected_at_acquire.append((token,key,h,a,e,matches,b.revision,b.fingerprint(),tuple(b.pages),int(core.chemistry.tick)))
                return real_acquire(b,key,h,a,e,**kw)
            updates=int(stats.get('spiking_token_updates',0))
            print('GOA_STOCK_SEEDED_TRAINING',json.dumps(dict(seed=SEED,lesson=i,ticks=int(core.chemistry.tick)-start,
                tick_calls=len(seen_ticks),updates=updates,events=len(session.events),actual_frame_captures=len(records),
                unmatched_frames=len(missing)),sort_keys=True),flush=True)
            with patch.object(NativeKnowledgeCore,'acquire',observe_acquire):
                status=session.learn_observed(f'fixture-page-{i}') if updates else 'no_native_update'
            tick=int(core.chemistry.tick)
            m=dict(cue_pin,lesson=i,seed=SEED,ticks=tick-start,actual_tick_calls=len(seen_ticks),updates=updates,events=len(session.events),actual_frame_captures=len(records),
                unmatched_frames=len(missing),eventful=sum(e.local_delivery and e.spikes>0 and e.mesh_tags>0 for a,e in session.events),
                stock_status=status,hkb_commit=False,correlation=False,source_fallback=False)
            metrics.append(m)
            print('GOA_STOCK_SEEDED_STOCK_ACQUIRE',json.dumps(m,sort_keys=True),flush=True)
            self.assertLessEqual(len(seen_ticks),MAX_TICKS);self.assertEqual(tick,core.moe_cortex.global_clock_tick)
            if status!='acquired' or len(selected_at_acquire)!=1:
                m['outcome']='no_genuine_selected_acquisition';break
            tok,key,h,a,event,matches,rev,sha,pages,pretick=selected_at_acquire[0]
            page=next(p for p in bank.pages if p.key==key)
            m.update(event_key=event.key,selected_tick=event.tick,selected_zone=event.zone,spikes=event.spikes,mesh=event.mesh_tags,energy=event.energy,precommit_pages=len(pages))
            if len(matches)!=1 or tok!=token or h is not source or rev!=reserve.bank_revision or sha!=reserve.bank_sha or page.event!=event.key or not start<event.tick<=pretick:
                m['outcome']='precommit_capture_mismatch';break
            capture,=matches;d=dict(capture[4]);old=None
            if d['record']!='source':
                oldpage=next((p for p in pages if p.key==d['record']),None)
                if oldpage is None:m['outcome']='unknown_original_selected_record';break
                old=(oldpage.key,oldpage.revision,oldpage.fingerprint,oldpage.event,oldpage.code.fingerprint)
            lane=SelectedLane(d['tick'],d['zone'],d['record'],d['kind'],d['tile'],d['geometry'],d['base'],d['afferent'],d['dose'],old)
            rec=dg(('fixture-original-capture.v2',token,event.key,capture[4],capture[5],capture[6],capture[7]))
            epoch+=1
            selected=SelectedAcquisition(FIXTURE,authority,clock,core,bank,epoch,rev,sha,not any(p.key=='source' for p in pages),
                h.fingerprint,event,lane,capture[5],capture[6],capture[7],page.key,page.revision,page.fingerprint,page.event,rec)
            entry.update(state='captured',capture=capture,session=session,event=event,page=page,selected=selected)
            m.update(actual_lane=lane.record,kind=lane.kind,tile=lane.tile,dose=lane.dose,original_capture_receipt=rec,
                observed_source_stamp_match=event.source==h.fingerprint,source_fallback=old is None and lane.record=='source',
                acquired_page_carrier_match=page.code.fingerprint==source.fingerprint)
            print('GOA_STOCK_SEEDED_SELECTED_CAPTURE',json.dumps(m,sort_keys=True),flush=True)
            self.assertEqual(page.code.fingerprint,source.fingerprint)
            try:
                verify_selected_acquisition(receipt=selected,owner=core,bank=bank,page=page,event=event,authority=authority,clock=clock,
                    current_epoch=epoch,current_tick=tick,authenticate_capture=lambda s,p,e,t:verify_capture(entry,s,p,e,t),allow_fixture=True)
            except ValueError as ex:m['outcome']='selected_lane_refused';m['refusal']=str(ex);break
            # External fixture commits only its predeclared semantic tuple.
            fact=hkb.Fact(*target);world=before.revise(add=(fact,));epoch+=1
            self.assertIs(world.records[fact.key],fact);self.assertNotIn(fact.key,before.records)
            m.update(hkb_commit=True,map_generation=world.version)
            print('GOA_STOCK_SEEDED_EXTERNAL_COMMIT',json.dumps(m,sort_keys=True),flush=True)
            direct=nested_reason(world,Query(fact.subject,fact.role),(),owner='fixture-owner',context='ctx',expected_generation=world.version,expected_scope_version=world.scope_versions['ctx'],budget=nb)
            direct_env=resolve_envelope(world,direct,(),cue64=cue,replay_budget=nb,verification_budget=eb,
                qualify_complete=lambda w,r,l:w is world and l==() and tuple(x.obj for x in w.lookup('ctx',fact.subject,fact.role))==tuple(x.object for x in r.values)==(fact.obj,))
            fp0=direct_env.leaves[0].fact
            commit=SourceCommit(reserve,selected,world,fact,world.version,world.scope_versions['ctx'],direct_env.law_digest,epoch,tick,
                dg(('fixture-source-commit.v2',token,semantic_obs,rec,world.version)),token,token)
            entry.update(state='committed',factpin=fp0,commit=commit)
            correlation=make_verifier(entry).verify(**correlation_args(entry))
            entry.update(state='published_fixture',correlation=correlation)
            self.assertFalse(correlation.production_association_permitted or correlation.execution_permitted or correlation.write_permitted)
            m.update(hkb_commit=True,correlation=True,outcome='fixture_source_correlated',map_generation=world.version)
            print('GOA_STOCK_SEEDED_ORIGINAL_CORRELATION',json.dumps(m,sort_keys=True),flush=True)
            if i==0:old_lease=view.compose(*(view.address(page.key,r) for r in ROLES))
        # Never construct a composed proof on incomplete/old-selected input.
        print('GOA_STOCK_SEEDED_ACQUISITIONS',json.dumps(metrics,sort_keys=True))
        if len(ledger)!=2 or not all(x['state']=='published_fixture' for x in ledger):
            attempted=len(metrics)
            if attempted==1:
                metrics.append(dict(seed=SEED,lesson=1,outcome='blocked_by_first_source',ticks=0,actual_tick_calls=0,
                                    events=0,actual_frame_captures=0,hkb_commit=False,correlation=False,source_fallback=False))
            partial=dict(initial,status='partial_refusal',attempted=attempted,lessons=metrics,typed_preflight=False,
                         fixture_only=True,additional_physical_ticks=0,execution_permitted=False)
            print('GOA_STOCK_SEEDED_RESULT',json.dumps(partial,sort_keys=True))
            return partial
        x,y=ledger
        self.assertIsNot(x['event'],y['event']);self.assertNotEqual(x['event'].key,y['event'].key)
        self.assertIsNot(x['page'],y['page']);self.assertNotEqual(x['page'].key,y['page'].key)
        self.assertNotEqual(x['reservation'].token,y['reservation'].token)
        self.assertNotEqual(x['commit'].fact.source,y['commit'].fact.source)
        self.assertIsNot(x['commit'].world,world);self.assertIs(y['commit'].world,world)
        self.assertIs(world.records['f0'],x['commit'].fact)
        self.assertNotEqual(x['factpin'].version,world.version)
        snapshot=lambda:(bank.fingerprint(),data_sha256(core.export_runtime_state()),data_sha256(export_native_bundle(core)['weights']),int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
        before=snapshot()
        def unchanged():self.assertEqual(snapshot(),before)
        def deny_tick(*a,**kw):raise AssertionError('GOA composed preflight attempted a physical tick')
        refusals=[]
        with patch.object(type(core.life),'tick',deny_tick):
            # The historical commit remains exactly original; it cannot be
            # verified as current after Map revision or rewritten to latest Map.
            args=correlation_args(x)
            with self.assertRaises(ValueError):make_verifier(x).verify(**args)
            refusals.append('old-correlation-current-cut')
            with self.assertRaises(ValueError):make_verifier(x).verify(**(args|{'world':world}))
            refusals.append('old-correlation-repin')
            with self.assertRaises(ValueError):view.validate(old_lease,owner=core,bank=bank)
            refusals.append('old-native-lease')
            # External fixture-only law declarations; not learner authority.
            laws=(hkb.Law('inner',('p',),'h',None,('fit-fixture-inner',)),hkb.Law('outer',('h','q'),'t',None,('fit-fixture-outer',)))
            r=nested_reason(world,Query('a','t'),laws,owner='fixture-owner',context='ctx',expected_generation=world.version,expected_scope_version=world.scope_versions['ctx'],budget=nb)
            def endpoints(w):
                base=tuple(f.obj for f in w.lookup('ctx','a','p'));return base,tuple(f.obj for b in base for f in w.lookup('ctx',b,'q'))
            def complete(w,r,l):return w is world and l==laws and endpoints(w)==(('b',),('c',)) and tuple(v.object for v in r.values)==('c',)
            def qualify(w,l,n,r):return w is world and ((l==laws[0] and (n.claim.subject,n.claim.predicate,n.claim.object)==('a','h','b')) or (l==laws[1] and (n.claim.subject,n.claim.predicate,n.claim.object)==('a','t','c')))
            opts=dict(cue64=first_cue,replay_budget=nb,verification_budget=eb,qualify_complete=complete,qualify_law=qualify)
            env=resolve_envelope(world,r,laws,**opts);self.assertEqual(env.status,'conditional_derived')
            self.assertEqual(tuple(l.fact.id for l in env.leaves),('f0','f1'))
            current=current_cut();current_receipts={};items=[];rows=[]
            def current_requalify(entry,leaf,w,cut):
                # Explicit fixture authority: original external commit and
                # independently admitted source correlation remain unchanged.
                # Actual current Map row identity and typed predicate/source
                # checked separately at current external monotonic cut.
                res=entry['reservation'];sc=entry['commit'];corr=entry['correlation'];sel=entry['selected'];fact=w.records.get(leaf.fact.id);p=entry['page'];e=entry['event']
                if (w is not world or cut[0] is not w or cut[1:]!=current_cut()[1:] or entry['state']!='published_fixture' or
                    res is not sc.reservation or sc.selected is not sel or sc.world.records.get(sc.fact.key) is not sc.fact or fact is not sc.fact or
                    corr.token!=res.token or corr.fact!=entry['factpin'] or corr.observed_receipt!=sel.observed_receipt or corr.event_key!=e.key or corr.epoch!=sc.epoch or
                    (fact.key,fact.scope,fact.subject,fact.role,fact.obj,fact.source)!=res.expected_fact or
                    (leaf.fact.id,leaf.fact.context,leaf.fact.subject,leaf.fact.predicate,leaf.fact.object,leaf.fact.source)!=res.expected_fact or
                    leaf.fact.version!=w.version or leaf.fact.scope_version!=w.scope_versions.get(fact.scope) or leaf.independence_group!=fact.source or
                    res.native_owner is not core or res.bank is not bank or res.authority is not authority or res.clock is not clock or not any(pp is p for pp in bank.pages)):
                    raise ValueError('external fixture original/current typed source mismatch')
                verify_selected_acquisition(receipt=sel,owner=core,bank=bank,page=p,event=e,authority=authority,clock=clock,
                    current_epoch=cut[1],current_tick=cut[2],authenticate_capture=lambda s,p,e,t:verify_capture(entry,s,p,e,t),allow_fixture=True)
                # Separate current requalification receipt, not a rewritten
                # SourceCommit or replayed historical SourceCorrelation.
                return dg(('fixture-current-source.v1',res.token,sc.source_receipt,sel.observed_receipt,leaf.fact.key,env.seal,env.law_digest,cut[1],cut[2],p.fingerprint))
            for leaf,entry in zip(env.leaves,ledger):
                p=entry['page'];e=entry['event'];sel=entry['selected']
                current_receipt=current_requalify(entry,leaf,world,current);current_receipts[leaf.fact.id]=(entry,leaf,current_receipt)
                lease=view.compose(*(view.address(p.key,role) for role in ROLES))
                with role_session(core,bank,view=view,lease=lease,mode='observe',budget=2,record_dendrites=False):
                    with port.knowledge_window(core,core.get_vec64(LESSONS[len(items)][0][0]),0) as pending:plan=pending.plan
                if p.zone not in plan.zones:
                    unchanged()
                    partial=dict(initial,status='current_role_deferred',attempted=2,lessons=metrics,typed_preflight=False,
                                 fixture_only=True,additional_physical_ticks=0,execution_permitted=False,
                                 deferred_fact=leaf.fact.id,refusals=refusals)
                    print('GOA_STOCK_SEEDED_RESULT',json.dumps(partial,sort_keys=True))
                    return partial
                native=NativeBinding(leaf.fact,p.key,p.revision,p.fingerprint,p.event,p.zone,tuple((role,0) for role in ROLES),plan.weights[plan.zones.index(p.zone)])
                items.append(NativeDAGInput(leaf.node,leaf.ordinal,native,lease,plan))
                addresses=tuple((a.key,a.role,a.revision,a.page_sha,a.event,a.field_sha) for a in lease.addresses)
                ref=DAGSource(leaf.fact.id,leaf.independence_group,current_receipt,lease.h.fingerprint,addresses,plan.zones,plan.weights,plan.energy,lease.lineage,lease.context_epoch)
                rows.append(AssociationRow(leaf.node,leaf.ordinal,leaf.fact,ref,e,sel.observed_receipt,sel))
            items=tuple(items);rows=tuple(rows);b=AssociationBatch(FIXTURE,authority,clock,world,core,bank,epoch,current[2],current[2],bank.revision,env.snapshot,env.seal,env.law_digest,rows)
            def auth(batch,row,page):
                receipt=current_receipts.get(row.fact.id)
                if batch is not b or receipt is None:return False
                entry,leaf,sha=receipt
                return (any(row is rr for rr in rows) and row.acquisition_event is entry['event'] and page is entry['page'] and row.native.receipt_sha==sha and
                    row.selected_acquisition is entry['selected'] and current_requalify(entry,leaf,world,current)==sha)
            def selected_auth(sel,p,e,t):
                return any(verify_capture(entry,sel,p,e,t) for entry in ledger)
            def admit(batch=b,ins=items):
                a=ExternalAssociationAdapter(read_batch=lambda:batch,authenticate_acquisition=auth,authority=authority,clock=clock,
                    owner=core,bank=bank,allow_fixture=True,authenticate_selected=selected_auth)
                g=NestedNativeGuard(capture_current=a.bind_capture(world,env,ins),authority=authority,clock=clock,owner=core,bank=bank,view=view,allow_fixture=True)
                return g.consume(g.issue(world,r,laws,ins,**opts))
            result=admit();self.assertEqual(len(result.steps),2);self.assertFalse(result.execution_permitted or result.write_permitted)
            self.assertEqual(tuple(s.leaf.fact.id for s in result.steps),('f0','f1'))
            for step,entry in zip(result.steps,ledger):
                self.assertEqual(tuple(l.kind for l in step.routes),ROLES)
                self.assertTrue(all(l.page_event==entry['event'].key and l.page_key==entry['page'].key and l.fact==step.leaf.fact for l in step.routes))
            self.assertEqual(tuple(step.source.receipt_sha for step in result.steps),tuple(current_receipts[l.fact.id][2] for l in env.leaves))
            # Current requalification is not accepted for an unrelated Map or
            # stale source pin even if old immutable source correlation exists.
            altered=world.revise(retract=('f0',),add=(replace(x['commit'].fact,source='other-group'),))
            for label,w,lf,cut in (
                ('foreign-same-digest-map',hkb.Map(dict(world.entities),world.roles,world.facts),env.leaves[0],current),
                ('changed-current-row',altered,env.leaves[0],current),
                ('wrong-source-group',world,replace(env.leaves[0],independence_group='other'),current),
                ('stale-current-cut',world,env.leaves[0],(world,epoch-1,current[2]))):
                with self.assertRaises(ValueError):current_requalify(x,lf,w,cut)
                refusals.append(label)
            for label,bb,ii in (
                ('rows-swapped',replace(b,rows=rows[::-1]),items),
                ('inputs-swapped',b,items[::-1]),
                ('cross-event-reuse',replace(b,rows=(rows[0],replace(rows[1],acquisition_event=rows[0].acquisition_event))),items),
                ('cross-current-source-receipt',replace(b,rows=(rows[0],replace(rows[1],native=replace(rows[1].native,receipt_sha=rows[0].native.receipt_sha)))),items),
                ('old-map-pin',replace(b,snapshot=replace(b.snapshot,generation=x['commit'].world.version)),items),
                ('old-source-pin',replace(b,rows=(replace(rows[0],fact=x['factpin']),rows[1])),items),
                ('role-order',replace(b,rows=(replace(rows[0],native=replace(rows[0].native,addresses=rows[0].native.addresses[::-1])),rows[1])),items)):
                with self.assertRaises(ValueError):admit(bb,ii)
                refusals.append(label)
            unchanged()
        passed=dict(initial,status='fixture_multi_source_conditional_preflight',attempted=2,lessons=metrics,typed_preflight=True,proof_kind=env.status,
            fact_order=[l.fact.id for l in env.leaves],law_order=[l.law for l in env.laws],
            original_generations=[e['commit'].world.version for e in ledger],current_generation=world.version,
            original_scope_versions=[e['commit'].scope_version for e in ledger],current_scope_version=world.scope_versions['ctx'],
            current_receipts=[current_receipts[l.fact.id][2] for l in env.leaves],ordered_role_lanes=sum(len(s.routes) for s in result.steps),
            source_groups=[l.independence_group for l in env.leaves],refusals=refusals,additional_physical_ticks=0,execution_permitted=False,
            fixture_only=True,old_correlation_not_repinned=True,stock_state_unchanged=True)
        print('GOA_STOCK_SEEDED_RESULT',json.dumps(passed,sort_keys=True))
        return passed
