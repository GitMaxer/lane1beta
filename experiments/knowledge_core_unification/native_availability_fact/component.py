"""Source-qualified availability vs selection: detached actual SLL component.
No Flat organism, learning, target injection into inference, or generation claim.
Fixture W and physical frames are constructive controls; current native fact
authority is independently obtained via existing ReadLease/FactTraceBank API.
"""
from __future__ import annotations
import hashlib,json,resource,time
from pathlib import Path
from types import SimpleNamespace as NS
import torch
from ziwago.cortex.moe_cortex import ZoneEventFrame
import ziwago.cortex.moe_cortex as _moe
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.cognition.language.eos_objective import native_eos_row
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.cortex.spiking_language import _PREDICTIONS
from test_trace_bank import Tests as FactFixture
from trace_bank import trace_digest
import test_trace_bank,trace_bank,reader,edge_index

NATIVE={
 "cortex/moe_cortex.py":"e9be382b084c3362a0b91b920e80ef766a634adf9f653e3f12063db665a2c7d9",
 "cortex/spiking_language.py":"42141f028a6162d6c3c6462a75073b1baee37d12156218cbfd930f5626614ba8",
 "organism/flat.py":"65a3d70f2b944a4e4b4f0421fe7eeb1f2cc2354c4b087f61d2ec62b12165dd30",
 "organism/trainer_handoff.py":"feb39e6d0ee32e9f0673c43e9325b209ab4a34b922a1ad6cdc76751f868dbc5d",
 "cognition/language/coincidence_sll.py":"79506b6c2972556bbc15e55bde46066f75150bb899ebb6440af59e8eaa9274d9",
 "cognition/language/eos_objective.py":"5152961124d681b882e4e87e72cc60972a0eb66ce85997c462b865b4fda93814",
 "cognition/language/speech_trace.py":"8b70838fbfeb3c1c3d07cb82964980c4824aa00501e50542e221ea92b4028c2b",
}
COMPONENTS={
 test_trace_bank:"5dfb5632f330025636f61ddff9c34e2463358a5da9c3058a1b7ce6b0443860ed",
 trace_bank:"d53b5273e0f1f04387ae38b7ed6d999576f60d23055aab6f577f96c0bc426211",
 reader:"b2f583fca1f8ee7a9534fdef4378abbb04c83b6eb64e343ddd3c60b899b3ee40",
 edge_index:"3fc38ef4e0339efee13ca0cb77f7aa1da76130b07bdf2f863699c50fcce3b76b"}
EOS=50256;CONTENT=101;V=50257
def req(v,m):
    if not v:raise ValueError(m)
def pins():
    root=Path(_moe.__file__).resolve().parents[1]
    for p,h in NATIVE.items():
        req(hashlib.sha256((root/p).read_bytes()).hexdigest()==h,"unqualified native source "+p)
    for m,h in COMPONENTS.items():
        req(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==h,"unqualified fact component")

def frame(tick,kind,coordinate=0):
    # All receipts are constructive and valid for actual Coincidence metadata.
    # Same raw zonal spike and nonzero Mesh amplitude for event/recurrency,
    # differing final source. Raw zonal proposal is not final availability.
    req(kind in ("zonal","recurrent","silent"),"control")
    spikes=torch.zeros(2,1,128);spikes[0,0,0]=1.
    ff=torch.zeros(2,1,64);ff[0,0,coordinate]=1.
    activity=torch.zeros(1,128);source=torch.full((1,128),-1,dtype=torch.int64)
    proposal=torch.full_like(source,-1);proposal[0,0]=0
    if kind!="silent":
        activity[0,0]=1.;source[0,0]=0 if kind=="zonal" else -2
    return ZoneEventFrame(tick,(0,),torch.tensor([1.,0.]),spikes,
             mesh_activity=activity,mesh_final_source=source,mesh_winner_zones=proposal,
             zone_afferents=ff,router_input=ff[0])

def fixture_loop():
    # Component-only exact native feature implementation with a declared two
    # nonzero column fixture, no learned W, private state or target-driven
    # modification between decisions. Full ordered 50,257 competition.
    owner=NS(n_in=64,neurons_per_column=128,n_columns=2)
    loop=CoincidenceLanguageLoop(owner,seed=4319,collect_telemetry=True)
    loop.token_ids=list(range(V));loop.token_to_col={x:x for x in loop.token_ids}
    loop.w_projector=torch.zeros((loop.d_features,V),dtype=torch.float32)
    loop.w_projector[0,EOS]=1.;loop.w_projector[1,CONTENT]=1.
    loop.learning_enabled=False
    return loop

def distribution(loop,kind,coordinate,position,prefix,first_tick,fact_status):
    frames=tuple(frame(first_tick+i,kind,coordinate)for i in range(4))
    out=NS(zone_event_frames=frames,language_onset=position==0)
    scores=loop.predict(out,loop.token_ids)
    req(scores.shape==(V,) and bool(torch.isfinite(scores).all()),"full native score vector")
    event=loop.last_spike_nonzero;argmax=int(scores.argmax())
    raw=native_eos_row(loop.token_ids,scores,EOS,eventful=event)
    # Use actual native decision-record and commit-marking helper. The
    # selected branch is constructed only for this unit fixture from the real
    # availability and full logits, NOT a run of native generation.
    ledger=dict(position=position,prefix=list(prefix),candidate_count=V,learned_vocabulary_count=V,
        mesh_event_available=event,decision_status="decoder_event_available" if event else "no_mesh_event",
        argmax_token_id=argmax,raw_eos=raw)
    selected=argmax if event else None
    local=NS()
    record=Flat._token_decision_record(local,ledger,selected_token_id=selected,
        branch_token_ids=list(prefix)+([selected]if event else []),
        status="selected_by_search"if event else "no_mesh_event",
        surface_token_ids=[selected]if event and selected!=EOS else [])
    local.last_token_evidence_trace=[record]
    Flat._mark_token_evidence_committed(local)
    req(loop not in _PREDICTIONS and loop.total_updates==0,"no learning receipt")
    return dict(ledger=record,actual_event=event,actual_argmax=argmax,actual_raw_eos=raw,
         fact_status=fact_status,ticks=[f.tick_id for f in frames],
         final_source_zonal=int(sum((f.mesh_final_source>=0).sum().item() for f in frames)),
         raw_zonal_spikes=int(sum(f.spikes_by_zone.count_nonzero().item() for f in frames)),
         raw_mesh_activity=float(sum(f.mesh_activity.sum().item() for f in frames)),
         feature_norm=float(loop.last_features.norm()),score_sha=data_sha256(scores),
         feature_sha=data_sha256(loop.last_features))

def classify(rows,target):
    """Check a bounded exact two-position diagnostic receipt; fact authority is
    reported separately and never used to pick scores, commits, or category."""
    req(type(target)is int and 0<=target<V and target!=EOS and 1<=len(rows)<=2,"bounded diagnostic")
    selected=[];terminal=None;categories=[];seen_ticks=[]
    for i,r in enumerate(rows):
        l=r["ledger"];d=l["decision"];event=r["actual_event"];winner=r["actual_argmax"];raw=r["actual_raw_eos"]
        req(terminal is None and type(event)is bool and type(winner)is int and 0<=winner<V
            and l["position"]==i and l["prefix"]==selected and l["learned_vocabulary_count"]==V
            and l["candidate_count"]==V and l["mesh_event_available"]is event
            and l["argmax_token_id"]==winner and l["raw_eos"]==raw,
            "actual decoder receipt mismatch")
        req(type(r["final_source_zonal"])is int and (r["final_source_zonal"]>0)==event,
            "no inferred legacy source, exact final-zonal availability required")
        ticks=r["ticks"];req(len(ticks)==4 and all(type(t)is int for t in ticks)
            and ticks==list(range(ticks[0],ticks[0]+4))
            and (not seen_ticks or ticks[0]>seen_ticks[-1]),"actual component tick chronology")
        seen_ticks.extend(ticks)
        req(raw["eos_token_id"]==EOS and raw["available"]is event,
            "raw EOS availability mismatch")
        if not event:
            req(raw["winner_token_id"]is None and all(raw[k]is None for k in ("eos_rank","eos_probability","eos_margin"))
                and l["decision_status"]=="no_mesh_event" and d==dict(status="no_mesh_event",
                selected_token_id=None,branch_token_ids=selected,surface_token_ids=[],committed=False),
                "eventless distribution cannot commit EOS or any token")
            terminal="NO_EVENT_ONSET" if i==0 else "NO_EVENT_CONTINUATION"
            categories.append(terminal);continue
        req(raw["winner_token_id"]==winner and type(raw["eos_rank"])is int and
            l["decision_status"]=="decoder_event_available" and d==dict(status="selected_by_search",
            selected_token_id=winner,branch_token_ids=selected+[winner],
            surface_token_ids=[]if winner==EOS else [winner],committed=True),
            "eventful actual argmax/decision mismatch")
        selected.append(winner)
        if winner==EOS:
            terminal="EVENTFUL_EARLY_EOS" if i==0 else "EVENTFUL_EOS_AFTER_CONTENT"
            categories.append(terminal)
        else:categories.append("EVENTFUL_CORRECT_CONTENT"if i==0 and winner==target else "EVENTFUL_WRONG_CONTENT")
    # Output knowledge expression is resolved only on actual complete sequence.
    if selected==[target,EOS]:result="EXACT_CONTENT_AND_EOS_COMPONENT"
    elif selected==[EOS]:result="EARLY_EOS_COMPONENT"
    elif terminal=="NO_EVENT_ONSET":result="ONSET_UNAVAILABLE"
    elif terminal=="NO_EVENT_CONTINUATION":
        result="CORRECT_CONTENT_CONTINUATION_UNAVAILABLE"if selected==[target] else "WRONG_CONTENT_CONTINUATION_UNAVAILABLE"
    elif terminal=="EVENTFUL_EOS_AFTER_CONTENT":result="WRONG_CONTENT_WITH_EOS_COMPONENT"
    else:result="EVENTFUL_INCOMPLETE_COMPONENT"
    return dict(status=result,positions=categories,decision_ids=selected,
         fact_status=[r["fact_status"]for r in rows],eventful=[r["actual_event"]for r in rows],
         selected_row_authority_not_used=True)

def main():
    pins();torch.set_num_threads(1);start=time.monotonic();torch.manual_seed(4319)
    fixture=FactFixture("test_actual_native_global_conflict_fact_unique_and_prefix")
    fixture.setUp()
    try:
        # Exact native registration invoked through fact component, constructive
        # payload IDs unrelated to semantic target/W. Both facts share row 0,
        # global trace ambiguous, independent fact scopes remain unique.
        req(fixture.write("a","actual-a",[11,EOS])=="unique","first actual trace")
        req(fixture.write("b","actual-b",[12,EOS])=="ambiguous","same row global collision")
        native_trace=trace_digest(fixture.ro)
        a,b=fixture.read("query"),fixture.read("b")
        req(a["pole_idx"]==b["pole_idx"]==0 and a["trace_status"]==b["trace_status"]=="unique"
            and fixture.ro.episode_trace_status(0)=="ambiguous","actual stable Row/Fact distinction")
        req(fixture.read("query",[11],1)["trace_status"]=="unique"
            and fixture.read("query",[CONTENT],1)["trace_status"]=="no_authority",
            "actual fact prefix authority, not a decoder output override")
        loop=fixture_loop();w=data_sha256(loop.w_projector)
        # Same current onset authority across independent controls. Every
        # continuation re-queries the actual fact lease using the committed
        # prefix, so the constructed W's content 101 cannot borrow trace 11.
        # The fact trace token IDs do not enter any score, frame or W.
        scenarios={
           "silent_onset":[("silent",0)],
           "recurrent_only_onset":[("recurrent",0)],
           "eventful_early_eos":[("zonal",0)],
           "correct_then_silent":[("zonal",1),("recurrent",0)],
           "correct_then_eos":[("zonal",1),("zonal",0)],
        }
        records={}
        for name,seq in scenarios.items():
            decisions=[];rows=[]
            for i,(kind,coordinate) in enumerate(seq):
                status=fixture.read("query",decisions,i)["trace_status"]
                r=distribution(loop,kind,coordinate,i,decisions,1+4*i,status);rows.append(r)
                if r["actual_event"]:decisions.append(r["actual_argmax"])
            records[name]=(rows,classify(rows,CONTENT))
        expected={"silent_onset":"ONSET_UNAVAILABLE","recurrent_only_onset":"ONSET_UNAVAILABLE",
         "eventful_early_eos":"EARLY_EOS_COMPONENT","correct_then_silent":"CORRECT_CONTENT_CONTINUATION_UNAVAILABLE",
         "correct_then_eos":"EXACT_CONTENT_AND_EOS_COMPONENT"}
        req(all(records[n][1]["status"]==v for n,v in expected.items()),"classification")
        req(all(records[n][0][0]["fact_status"]=="unique"for n in records)
            and all(records[n][0][1]["fact_status"]=="no_authority"for n in ("correct_then_silent","correct_then_eos")),
            "current fact prefix rather than cached onset authority")
        rr=records["recurrent_only_onset"][0][0]
        req(rr["raw_zonal_spikes"]==4 and rr["raw_mesh_activity"]==4. and rr["final_source_zonal"]==0
            and rr["feature_norm"]==0. and not rr["actual_event"],"recurrent proposal is not event")
        import copy
        # Negative receipt controls: silence cannot be upgraded to learned EOS;
        # prefix and raw winner cannot be silently replaced.
        for which in ("eventless_commit","wrong_prefix","wrong_winner","after_terminal"):
            if which=="eventless_commit":
                bad=copy.deepcopy(records["recurrent_only_onset"][0])
                bad[0]["ledger"]["decision"].update(status="selected_by_search",selected_token_id=EOS,
                    branch_token_ids=[EOS],committed=True)
            elif which=="wrong_prefix":
                bad=copy.deepcopy(records["correct_then_eos"][0]);bad[1]["ledger"]["prefix"]=[42]
            elif which=="wrong_winner":
                bad=copy.deepcopy(records["eventful_early_eos"][0]);bad[0]["ledger"]["argmax_token_id"]=CONTENT
            else:
                bad=copy.deepcopy(records["eventful_early_eos"][0])+copy.deepcopy(records["correct_then_eos"][0][1:])
            try:classify(bad,CONTENT);raise AssertionError("incorrect receipt admitted")
            except ValueError:pass
        # Revoke the actual fact witness; physical bank/global trace unchanged,
        # fact authority removed; repeating the SAME fixed score component
        # yields identical score/read and diagnostic expression category.
        fixture.r.revoke(fixture.src["a"][1].occurrence_id)
        missing=fixture.read("query")["trace_status"]
        # Other current positive annotations still witness the fact but do
        # not have a captured native trace; this is MISSING, not no-authority.
        req(missing=="missing","revoked acquired trace with other observed annotations")
        m=distribution(loop,"zonal",0,0,[],1,missing)
        for key in ("para","conflicting"):
            fixture.r.revoke(fixture.src[key][1].occurrence_id)
        now=fixture.read("query")["trace_status"];req(now=="no_authority","all current fact witnesses revoked")
        r=distribution(loop,"zonal",0,0,[],1,now)
        orig=records["eventful_early_eos"][0][0]
        req((r["score_sha"],r["feature_sha"])==(m["score_sha"],m["feature_sha"])==
            (orig["score_sha"],orig["feature_sha"])
            and classify([r],CONTENT)["status"]==classify([m],CONTENT)["status"]=="EARLY_EOS_COMPONENT",
            "fact authority separate")
        req(data_sha256(loop.w_projector)==w and loop.total_updates==0 and trace_digest(fixture.ro)==native_trace,
            "unchanged frozen native readout weights/trace")
        results={n:z for n,(_,z) in records.items()}
        for n,(rrr,_) in records.items():
            print(json.dumps(dict(stage=n,result=results[n],rows=[{k:v for k,v in x.items()if k!="ledger"}for x in rrr]),sort_keys=True),flush=True)
        print(json.dumps(dict(status="ACTUAL_COMPONENT_DIAGNOSTIC_PASS_NO_GENERATION",
            count=len(records),negative_controls=4,actual_fact_contexts=2,stable_row=0,
            global_trace_conflict=True,actual_prefix_authority_checked=True,revocation_sequence=["unique","missing","no_authority"],same_frozen_scores=True,
            full_vocab=V,actual_sll_updates=0,synthetic_frame_receipts=4*(sum(len(x[0])for x in records.values())+2),
            runtime_physical_ticks=0,elapsed_s=time.monotonic()-start,
            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            release_permitted=False)),flush=True)
    finally:fixture.tearDown()
if __name__=="__main__":main()
