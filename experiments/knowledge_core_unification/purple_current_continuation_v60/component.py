"""Actual native Readout/source/lease/fact/edge component + recovery-loop fixture.
No Flat training, no native language output or learned EOS efficacy claim.
"""
import argparse, ast, hashlib, inspect, json, textwrap
from unittest.mock import patch
from trace_bank import FactReadScope
from pathlib import Path
from types import SimpleNamespace as S
import torch
from torch.nn import functional as F
import panel as rp
import relation_writer as rw
import relation_query as rq
import relation_preflight as run
import relational_fact_proposal as lp
import role_native_pilot as orig
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER,_init_bpe_worker,_worker_bpe_state,_bpe_encode_piece,_GPT2_PAT
from ziwago.organism.trainer_handoff import data_sha256
from relation_token import TokenFrame
from pilot_scope import capture_bank
from gate import SourceBoundary, guard_window, Result, Flat, _guarded_present, verify_pins, ContinuationRelationQuery

class Fixture:
    def __init__(self,a):
        self.dendritic_plateau_readout=DendriticPlateauMatrixReadout(d_vec=64,d_dend=64,max_pos=8,seed=2959)
        self.vsa=CompositionalVSABPEEncoder(str(a/'vocab.json'),str(a/'merges.txt'),seed=2959)
        self._id_to_token_raw=self.vsa.id_to_token
    def encode_text(self,text):
        v,m,c=_worker_bpe_state();return [i for piece in _GPT2_PAT.findall(" "+text.strip())for i in _bpe_encode_piece(piece,v,m,c)]
    def get_vec64(self,t):return self.vsa.project_token_to_cortex(t)

def owner(a,train):
    core=Fixture(a);events=rp.source_panel();facts=rp.observed_facts()
    mapping={r['key']:r for r in run.freeze(core,events,facts)}
    writer=rw.RelationWriter(core,events,facts);data=[]
    # Exact original native write and trace capture from source-bound fixture annotations.
    # No held teacher injection, no physical SLL, no acquired Flat owner.
    with writer.batch_scope(core,train,lambda _:None):
        for sid in train:
            e=writer.events[sid];ids=core.encode_text(e.prompt)
            ev,a,b=writer.begin_source(core,e.prompt,ids,_GPT2_BYTE_DECODER,True)
            sc=lp.SourceScope(core,e,a,b,writer.registry,writer.fact_registry,ids,_GPT2_BYTE_DECODER,writer.events)
            v=F.normalize(torch.stack([core.get_vec64(t)for t in ids]).sum(0),dim=0)
            p=sc.propose(core,sc.capture_clause(core,ids,v),v);assert p is not None
            data.append((sid,ids,p.anchor64.clone()));sc.close()
        for sid,ids,q in data:
            # Training payload is used only here as fixture teacher; never passed to gate.
            target=mapping[sid]['response_ids']
            row=ReadoutBanks._imprint_ca3_pole(writer.ro,q,ids,target,1.5)
            writer.ro.register_episode_trace(row,list(target)+[50256])
    assert len(writer.rows)==2 and writer.fact_bank.counts()['events']==len(train)
    return core,writer,mapping

def query(core,writer,sid):
    e=writer.events[sid];ids=core.encode_text(e.prompt);qctrl=rq.RelationQuery(core,writer,'fact',lambda _:None)
    qctrl.begin(e.prompt,False);qctrl.in_clause=True
    v=F.normalize(torch.stack([core.get_vec64(t)for t in ids]).sum(0),dim=0)
    if qctrl.source_scope is not None:qctrl.clauses.append(qctrl.source_scope.capture_clause(core,ids,v))
    p,info=qctrl.cleanup(v,writer.ro._compute_cortical_sdr2048(ids,normalize=False))
    qctrl.telemetry([p],[info[0][0] if info else 0.])
    prop=qctrl.source_scope.resolve_selected(core,p) if qctrl.source_scope is not None else None
    return qctrl,p,prop

def boundary(core,q,p,prop,prefix,ctx=None):
    if ctx is None:
        ctx=q.fact_context(core,prop,p,prefix,len(prefix)) if prop is not None else None
    frame=TokenFrame(p,data_sha256(p),tuple(prefix),len(prefix),prop,q.event.source_id,0)
    return SourceBoundary(core,q,frame,p,ctx)

def snapshot(w):
    # Native readout bank, native trace arrays, writer sidecar and registry active permit counts.
    return (capture_bank(w.ro).digest(),data_sha256([w.ro.w_episode_trace,w.ro.w_episode_trace_len]),
        w._digest_rows(),w.fact_bank.counts(),w.index.counts(),len(w.fact_registry._issued))

def exercise_window(gate,events,original=False,phase='awake',cap=1):
    calls=[];log=[]
    def present(core,x,**kw):
        calls.append(kw);mask=events[len(calls)-1]
        return S(zone_event_frames=(S(mesh_activity=torch.ones(1),mask=mask),),
                 spike_count_window=torch.zeros((1,1)),dwell_telemetry={})
    life=S(cfg=S(language_full_window=True,ticks_per_token=1),present=present)
    mech=S(_require_life=lambda:life,chemistry=S(phase=phase),spiking_language_loop=S(stop_on_zonal_event=True,
        _final_zonal_source_mask=lambda f:None if f.mask is None else torch.tensor([f.mask])))
    kwargs=dict(concepts=[],cortical_learning=False,hippocampal_learning=False,dwell_value_signal=0,min_dwell=1,extra_windows=cap)
    if original:r=Flat._present_language_window(mech,torch.zeros(1),**kwargs)
    else:r=guard_window(mech,torch.zeros(1),authorize=lambda frames:gate(),emit=log.append,**kwargs)
    return dict(calls=calls,telemetry=r.dwell_telemetry,frame_count=len(r.zone_event_frames),log=log)

def ast_parity():
    original=ast.parse(textwrap.dedent(inspect.getsource(Flat._present_language_window))).body[0]
    changed=ast.parse(inspect.getsource(_guarded_present)).body[0]
    changed.name=original.name
    changed.args.kwonlyargs=changed.args.kwonlyargs[:-2]
    changed.args.kw_defaults=changed.args.kw_defaults[:-2]
    # Remove exactly one inserted after-event guard, preserving original method AST.
    loop=next(n for n in changed.body if isinstance(n,ast.For))
    removed=loop.body.pop()
    assert isinstance(removed,ast.If) and ast.unparse(removed.test)=='attempt < extra_windows'
    assert ast.dump(original,include_attributes=False)==ast.dump(changed,include_attributes=False)
    original=ast.parse(textwrap.dedent(inspect.getsource(rq.RelationQuery.scope))).body[0]
    changed=ast.parse(textwrap.dedent(inspect.getsource(ContinuationRelationQuery.scope))).body[0]
    gate=[n for n in ast.walk(changed) if isinstance(n,ast.With) and any('ExitStack' in ast.unparse(x.context_expr) for x in n.items)]
    assert len(gate)==1
    assert ast.unparse(gate[0].body[-2]).startswith("if not training and self.mode == 'fact'")
    gate[0].body.pop(-2)
    assert ast.dump(original,include_attributes=False)==ast.dump(changed,include_attributes=False)

def execute(a,repo):
    verify_pins(repo)
    assert all(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==h for m,h in(run.PINS|orig.PINS|rq.PINS|rw.PINS).items())
    torch.set_num_threads(1)
    _init_bpe_worker(str(a/'vocab.json'),str(a/'merges.txt'))
    ast_parity();rows=[];cases=[]
    core,w,m=owner(a,run.TRAIN)
    try:
        # Same actual row can hold two context traces; scope binds actual contextual fact.
        assert [w.ro.episode_trace_status(i)for i in range(2)]==['ambiguous','ambiguous']
        for sid in run.HELD:
            q,p,prop=query(core,w,sid)
            try:
                assert q.selected is not None and prop is not None
                correct=tuple(m[sid]['response_ids']);assert len(correct)==1
                valid=boundary(core,q,p,prop,correct)
                before=snapshot(w);r=valid.authorize();assert r.admitted and snapshot(w)==before
                repeat=valid.authorize();assert not repeat.admitted and repeat.reason=='BOUNDARY_REPLAY'
                # Wrong prefix cannot use a forged positive apparent context; revalidation does
                # native prefix checking again and emits no token.
                wrong=(0,) if correct!=(0,) else (1,)
                oldctx=q.fact_context(core,prop,p,correct,1);before=snapshot(w)
                b=boundary(core,q,p,prop,wrong,oldctx);bad=b.authorize()
                assert not bad.admitted and bad.reason=='PREFIX_OR_TRACE_REFUSED' and snapshot(w)==before
                # Exhausted native learned trace (one content + closure) cannot open more output.
                e=boundary(core,q,p,prop,correct+(50256,),oldctx).authorize()
                assert not e.admitted
                # Integrate actual live authority callback into bounded existing mechanics fixture.
                before=snapshot(w);auth=boundary(core,q,p,prop,correct)
                good=exercise_window(auth.authorize,[False,True]);origwin=exercise_window(lambda:None,[False,True],original=True)
                assert {k:v for k,v in good.items() if k!='log'}=={k:v for k,v in origwin.items() if k!='log'}
                assert [z['token_event_at_start']for z in good['calls']]==[True,False]
                assert good['log'][0]['admitted'] and snapshot(w)==before
                bad=exercise_window(boundary(core,q,p,prop,wrong,oldctx).authorize,[False,True])
                assert len(bad['calls'])==1 and not bad['log'][0]['admitted'] and bad['telemetry']['recovery_extra_windows_used']==0
                # Already eventful or no observed mask must not consult even a valid source gate.
                for ev,phase in (([True],'awake'),([None],'awake'),([False],'sleep')):
                    def forbidden():raise AssertionError('authority consulted outside actual eventless boundary')
                    result=exercise_window(forbidden,ev,phase=phase)
                    assert len(result['calls'])==1 and not result['log']
                rows.append(dict(source=sid,row=q.selected.receipt.row,qualified=r.reason,duplicate=repeat.reason,
                    bad_prefix='PREFIX_OR_TRACE_REFUSED',exhausted=e.reason,stock_parity=True,allowed_ticks=good['frame_count'],denied_ticks=bad['frame_count']))
            finally:q.end_query()
        # Real unknown/conflict and no-current-source probes, no evaluator labels in gate.
        for sid in run.NEGATIVE:
            q,p,prop=query(core,w,sid)
            try:
                b=boundary(core,q,p,prop,(0,),{'trace_status':'unique','pole_idx':q.selected.receipt.row if q.selected else None})
                st=b.authorize();assert not st.admitted
                cases.append(dict(kind=sid,reason=st.reason))
            finally:q.end_query()
        # Actual lease close and query-obsolete revocation, with native prior context.
        for mode in ('closed_lease','obsolete_query','revoked_source','revoked_fact'):
            sid=run.HELD[0] if mode!='revoked_fact' else run.HELD[-1]
            q,p,prop=query(core,w,sid)
            correct=tuple(m[sid]['response_ids']);ctx=q.fact_context(core,prop,p,correct,1)
            auth=boundary(core,q,p,prop,correct,ctx)
            if mode=='closed_lease':q.lease.close()
            elif mode=='obsolete_query':q.end_query()
            elif mode=='revoked_source':w.registry.revoke(q.receipt.occurrence_id)
            else:
                # Genuine source registry revocation independent of query source.
                selected_slot=w.events[sid]
                found=[o for o in w.fact_registry._obs.values() if o.giver.identity==selected_slot.cue.literal and o.context.identity==selected_slot.context.literal]
                assert found
                for o in found:w.fact_registry.sources.revoke(o.giver.occurrence_id)
            st=auth.authorize();assert not st.admitted
            q.end_query();cases.append(dict(kind=mode,reason=st.reason))
    finally:w.close()
    # Candidate mechanical cap and stock cap0: admitted recovery does not
    # fabricate a final event if both actual masks are absent.
    permits=[]
    def allow():
        permits.append(1)
        return Result(True,'TEST_ONLY_VALID_BOUNDARY')
    silent=exercise_window(allow,[False,False])
    assert len(permits)==1 and len(silent['calls'])==2 and silent['telemetry']['recovery_extra_windows_used']==1 and not silent['telemetry']['recovery_windows'][-1]['final_zonal_event']
    def forbidden():raise AssertionError('cap0 or invalid cap consulted authority')
    off=exercise_window(forbidden,[False],cap=0)
    off_ref=exercise_window(forbidden,[False],cap=0,original=True)
    assert off==off_ref
    try:exercise_window(forbidden,[False,False],cap=2)
    except ValueError:pass
    else:raise AssertionError('cap above one not rejected')
    # New detached native component with one withheld context registration:
    # independent fact still qualified, same known row, no observed edge.
    core,w,m=owner(a,run.TRAIN[:-1])
    try:
        sid=run.HELD[-1];q,p,prop=query(core,w,sid)
        try:
            assert q.selected is not None
            correct=tuple(m[sid]['response_ids'])
            status,permit=w.qualify_fact(sid);assert status=='QUALIFIED' and permit is not None
            w.fact_registry.release(permit)
            view=w.index.read(w.ro,w.cues[sid],q.lease,q.selected);assert view.status=='UNKNOWN'
            st=boundary(core,q,p,prop,correct,{'trace_status':'unique','pole_idx':q.selected.receipt.row}).authorize()
            assert not st.admitted and st.reason=='EDGE_UNKNOWN'
            cases.append(dict(kind='withheld_context_on_known_row',reason=st.reason))
            # Explicit native fact qualification without an observed native trace
            # never grants the right to retry. Unknown edge already refuses above.
        finally:q.end_query()
    finally:w.close()
    # Same event/source with a mutated selected object cannot authorize; and
    # permit/source epoch invalidated AFTER a successful native trace read must
    # be denied before a physical retry. Mutation is only on this disposable fixture.
    core,w,m=owner(a,run.TRAIN)
    try:
        sid=run.HELD[0];q,p,prop=query(core,w,sid)
        try:
            prefix=tuple(m[sid]['response_ids']);ctx=q.fact_context(core,prop,p,prefix,1)
            forged_frame=TokenFrame(p.clone(),data_sha256(p),prefix,1,prop,sid,0)
            r=SourceBoundary(core,q,forged_frame,p,ctx).authorize()
            assert not r.admitted and r.reason=='NO_CURRENT_SOURCE_ROW'
            cases.append(dict(kind='equal_value_foreign_selected_tensor',reason=r.reason))
            pending=boundary(core,q,p,prop,prefix,ctx)
            origread=FactReadScope.apical_context
            def revoke_after_read(self,*args,**kw):
                result=origread(self,*args,**kw)
                assert result['trace_status']=='unique'
                w.registry.revoke(q.receipt.occurrence_id)
                return result
            with patch.object(FactReadScope,'apical_context',revoke_after_read):
                r=pending.authorize()
            assert not r.admitted and r.reason=='STALE_AFTER_NATIVE_PREFIX_READ'
            cases.append(dict(kind='revocation_after_successful_native_prefix_read',reason=r.reason))
        finally:q.end_query()
    finally:w.close()
    return dict(scope='detached actual native Readout/source/lease/fact/edge/trace fixture; real bounded loop with mocked physical masks, no native owner speech',rows=rows,refusals=cases,single_guard_ast_parity=True,mechanical_cap_checks={'admitted_but_unavailable_stays_unavailable':True,'one_existing_retry_only':True,'cap0_exact':True,'cap2_refused':True},release=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(execute(a.assets,a.repo),indent=2,sort_keys=True)+'\n')
