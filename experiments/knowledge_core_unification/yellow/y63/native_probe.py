"""Matched physical-dose actual awake rehearsal selected by native risk.

No sleep claim, held-target selection, external W fit, or inference override.
"""
import argparse,base64,copy,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import role_native_pilot as orig
import relation_preflight as prep
import relation_writer as rw
import relation_query as rq
import margin_guard as mg
import oct_panel as op
import oct_leaf as ol
import recovery_bridge as rb
from acquisition_ledger import AcquisitionLedger,RepeatedProvenance
from frozen_risk import FrozenMarginBank
from pilot_scope import capture_bank
from fresh_source_alias_capture import tensor
from selection import margins
from selection_many import choose_many
from probe_recovery import choose_rect,recover_actual_probe
SEEDS=(3779,3821)
ARMS=("benefit_old","risk_old","random_old")
def req(v,m):
    if not v:raise RuntimeError(m)
def run(a,emit):
    req(all(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==h for m,h in (prep.PINS|orig.PINS|rq.PINS|rw.PINS|ol.PINS).items()),"exact native helpers")
    torch,Flat,Pair,GenerationCase,score_raw,nr,observe=orig.ar.source(a.repo,a.assets)
    from ziwago.organism_core import ZiwagoOrganism
    from ziwago.cortex import spiking_language as sl
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    start=time.monotonic()
    def limit():req(time.monotonic()-start<3600 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and orig.ar.available()>=1245184,"bounded physical owner")
    owner=ZiwagoOrganism(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,auto_load_checkpoint=False,cortical_shape=(4,256),speech_representation="coincidence")
    core=owner.core_organism;writer=None
    try:
        req(type(core)is Flat,"actual composed owner")
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
        events=op.queries();facts=op.facts();rows=op.freeze(core,events,facts);mapping={r["key"]:r for r in rows}
        contexts=op.CONTEXTS[:8];events=tuple(e for e in events if e.context.literal in contexts and e.split in ("train","held_wrapper"));facts=tuple(f for f in facts if f.context.literal in contexts)
        writer=ol.OctWriter(core,events,facts,"q8");ledger=AcquisitionLedger();risk=FrozenMarginBank();onsets={};pairs={};history={};last=[None]
        def log(r):
            ledger.observe(r)
            if r["stage"]=="relation_token_result":last[0]=r
            if r["stage"]=="margin_guard":
                sid=r["lesson_id"].split("-",2)[2];w=int(r["lesson_id"].split("-")[0][4:]);pos=0 if r["role"]=="ONSET"else 1
                if w<=15:
                    prev=last[0];req(prev["source"]==sid and prev["pos"]==pos and prev["eventful"],"actual scored source position")
                    raw=base64.b64decode(prev["score_f32_b64"],validate=True);req(hashlib.sha256(raw).hexdigest()==prev["score_f32_sha256"],"actual score SHA")
                    e=-torch.softmax(torch.from_numpy(np.frombuffer(raw,dtype=np.float32).copy()),dim=0);e[r["target"]]+=1.
                    req(hashlib.sha256(e.numpy().tobytes()).hexdigest()==r["native_error_sha"],"actual native CE error")
                    def decode(f):
                        v=base64.b64decode(f["b64"],validate=True);req(hashlib.sha256(v).hexdigest()==f["sha256"],"actual feature SHA")
                        return np.frombuffer(v,dtype=np.float32).astype(np.float64)
                    history.setdefault(sid,{})[pos]=(decode(r["feature"]),decode(r["projected"]),e.numpy().copy(),r["gain"],r["target"])
            if r["stage"]=="margin_guard"and r["role"]=="ONSET":onsets[r["lesson_id"]]=r
            if r["stage"]=="native_pair_credit":pairs[r["lesson_id"]]=r
            emit(r)
        train_ctrl=ol.OctQuery(core,writer,"context",log);ctrl=ol.OctQuery(core,writer,"fact",emit)
        emit(dict(stage="start",seed=a.seed,arm=a.arm,regime="q8",geometry_version=ol.VERSION,owner=nr.digest(core),source=orig.ar.RUNTIME,observer_repair=a.observer_pin,cases=[mapping[e.source_id]for e in events],source_declaration=[e.declare()for e in events],fact_declaration=[dict(source_id=f.source_id,group=f.group,raw=f.raw.decode(),giver=vars(f.giver),receiver=vars(f.receiver),context=vars(f.context))for f in facts],execution_permitted=False))
        original_scope=orig.ar.PositionScope;original_update=sl._update_projector
        def train(wave,scheduled,guard):
            oldtick=core.chemistry.tick
            def factory(loop,mode,cap=None,eos=50256):
                scope=original_scope(loop,mode,cap,eos);guard.attach(scope,loop,original_update);return scope
            ledger.begin(wave,[r["key"]for r in scheduled]);onsets.clear();pairs.clear()
            try:
                with orig.ar.hook(orig.ar,"PositionScope",factory),orig.ar.hook(sl,"_update_projector",guard):
                    orig.train_wave(core,Flat,scheduled,Pair,wave,"context",writer,train_ctrl,log,nr,limit)
            finally:guard.detach()
            acq=ledger.finish();req(len(acq)==len(scheduled),"actual one capture per presentation")
            for lesson,g in onsets.items():risk.observe(g,pairs[lesson])
            req(core.chemistry.tick==oldtick+10*len(scheduled) and writer.fact_bank.counts()["events"]==len(ledger.records),"actual fixed acquisition")
            emit(dict(stage="wave_anchor",wave=wave,owner=nr.digest(core),clock=core.chemistry.tick,bank=capture_bank(writer.ro).digest(),sidecar=writer._digest_rows(),fact_counts=writer.fact_bank.counts(),index_counts=writer.index.counts(),acquisitions=[vars(x)for x in acq],feature_bytes=risk.feature_bytes,projector_sha=nr.data_sha256(core.spiking_language_loop.w_projector)))
        def panel(key,range_contexts):
            rs=[mapping[e.source_id]for e in events if e.split=="held_wrapper"and e.context.literal in range_contexts]
            return orig.panel(core,Flat,rs,ids,nr,observe,GenerationCase,score_raw,key,"fact",ctrl,emit,limit,max_tokens=2)
        wave=0;lastpanel={};summaries=[];acquired={}
        for phase in range(4):
            guard=mg.Guard("protect",log)
            for cursor in range(1+3*phase,4+3*phase):
                wave+=1;train(wave,[mapping[e.source_id]for e in op.schedule(events,cursor)],guard)
            want_rows=18*(phase+1);want_tick=540*(phase+1)+120*max(0,phase-1)
            req(core.chemistry.tick==want_tick and len(writer.rows)==want_rows and len(ledger.records)==want_tick//10,"actual pre-rehearsal inventory")
            allctx=contexts[:2*(phase+1)]
            if phase==0:
                pre=panel("phase-1",allctx);lastpanel=pre;acquired.update({k:bool(v["exact"])for k,v in pre.items()})
                summaries.append(dict(phase=1,pre_exact=sum(bool(v["exact"])for v in pre.values()),post_exact=sum(bool(v["exact"])for v in pre.values()),old_before=0,old_after=0,new_before=sum(bool(v["exact"])for v in pre.values()),new_after=sum(bool(v["exact"])for v in pre.values()),retained_prior=0,retained_pre_old=0,retained_pre_new=sum(bool(v["exact"])for v in pre.values()),original_retained=sum(acquired.values())))
                emit(dict(stage="phase_result",**summaries[-1],clock=core.chemistry.tick,owner=nr.digest(core)))
                continue
            snapshot=copy.deepcopy(ledger);snapshot.seal();fr=copy.deepcopy(risk);fr.seal();bank=core.life.hippo.episodic
            validator=RepeatedProvenance(writer,bank,snapshot);qualified=set()
            for e in bank.episodes:
                status,p=validator.pin(e)
                if p is not None and validator.qualify(p.payload)[0]=="qualified_current_source":qualified.add(p.source)
            validator.seal();req(len(qualified)==want_rows,"full actual current source inventory")
            W=core.spiking_language_loop.w_projector;wpin=nr.data_sha256(W);sources=sorted(qualified)
            original=fr.risk(W,core.spiking_language_loop.token_ids,sources)
            missing_onset=sorted(set(sources)-set(original));probes={};probe_receipts={}
            for sid in sources:
                if sid in original:
                    req(sid in history and 0 in history[sid],"exact actual historical source ONSET")
                    probes[sid]=history[sid][0][0];probe_receipts[sid]=dict(pair_id=original[sid]["pair_id"],target=original[sid]["target"],feature_sha=original[sid]["feature_sha"],probe_kind="actual_training_ONSET")
                else:
                    captured=[v for v in ledger.records.values()if v.source==sid];req(bool(captured),"actual acquired source without scored ONSET")
                    outcome=recover_actual_probe(core,Flat,mapping[sid],phase+1,captured[-1],writer,ctrl,nr,observe,GenerationCase,score_raw,orig,tensor,emit,limit,ids)
                    req(outcome is not None,"missing actual ONSET unrecovered by bounded training-source read")
                    probes[sid],rc=outcome;probe_receipts[sid]=dict(pair_id=rc["acquired_pair"],target=rc["target"],feature_sha=rc["feature"]["sha256"],probe_kind="actual_eventful_training_source_read")
            if missing_onset:
                # Restore may replace ephemeral payload identities. Re-pin
                # all current source receipts before selection, never reuse
                # stale earlier pointer identity.
                bank=core.life.hippo.episodic;renewed=RepeatedProvenance(writer,bank,snapshot);now=set()
                for e in bank.episodes:
                    status,p=renewed.pin(e)
                    if p is not None and renewed.qualify(p.payload)[0]=="qualified_current_source":now.add(p.source)
                renewed.seal();req(now==qualified,"exact current source repin after bounded read")
            W=core.spiking_language_loop.w_projector;req(nr.data_sha256(W)==wpin,"unchanged actual current W after source probe")
            cand=sorted({50256}|{x["target"]for x in probe_receipts.values()});cols={t:i for i,t in enumerate(core.spiking_language_loop.token_ids)}
            X=np.stack([probes[s]for s in sources]);M=W.detach()[:,[cols[t]for t in cand]].double().numpy();S=X@M
            yy=np.array([cand.index(probe_receipts[s]["target"])for s in sources]);mm=margins(S,yy)
            rr={sid:dict(**probe_receipts[sid],margin=float(mm[i]),risk=float(np.logaddexp(0.,-mm[i])))for i,sid in enumerate(sources)}
            for sid in original:req(abs(original[sid]["margin"]-rr[sid]["margin"])<1e-10 if set(cand)==set(fr._candidates)else True,"actual historical score parity when candidate inventory identical")
            emit(dict(stage="risk_snapshot",phase=phase+1,risk=rr,source_count=len(qualified),feature_bytes=len(sources)*516*4,projector_sha=wpin,candidate_columns=[dict(token=t,weight=tensor(W[:,cols[t]]))for t in cand],missing_original_ONSET=missing_onset,execution_permitted=False))
            complete={s for s in sources if set(history.get(s,{}))=={0,1}}
            missing_stop=sorted(s for s in sources if 1 not in history.get(s,{}))
            emit(dict(stage="position_inventory",phase=phase+1,source_count=len(sources),complete=sorted(complete),missing_STOP=missing_stop,missing_original_ONSET=missing_onset,rule="current_source_real_probe_actual_two_position_candidate",execution_permitted=False))
            prior=tuple(range(2*phase));quota=12//len(prior);context_ids=[int(s.split("-")[1])for s in sources]
            eligible=[sid for sid,c in zip(sources,context_ids)if c in prior and sid in complete]
            D=np.stack([sum(g*np.outer(X@z,e[[cols[t]for t in cand]].astype(np.float64))for _,z,e,g,_ in history[s].values())for s in eligible])
            proposed=choose_rect(sources,eligible,S,yy,D,context_ids,prior,quota)
            emit(dict(stage="benefit_snapshot",phase=phase+1,proposal=proposed,source_count=len(sources),execution_permitted=False))
            rng=random.Random(a.seed+7241+phase-1);chosen=[]
            for c in prior:
                pool=sorted(sid for sid in rr if int(sid.split("-")[1])==c and sid in complete);req(len(pool)>=quota,"actual balanced complete-position source pool")
                seq=sorted(pool,key=lambda sid:(-rr[sid]["risk"],sid))[:quota] if a.arm=="risk_old" else rng.sample(pool,quota)
                chosen.append(seq)
            chosen=[sid for group in zip(*chosen)for sid in group] if a.arm!="benefit_old" else proposed["chosen"]
            req(len(chosen)==len(set(chosen))==12,"fixed matched rehearsal lesson budget")
            emit(dict(stage="selection",phase=phase+1,arm=a.arm,chosen=chosen,source_risks=[rr[s]["risk"]for s in chosen],context_counts={str(c):quota for c in prior},eligible_sources=sorted(complete),selection_preheld=True,seed=a.seed))
            pre=panel(f"phase-{phase+1}-pre",allctx)
            req(all(writer.leaf_current(sid)for sid in chosen),"current source before actual rehearsal")
            wave+=1;train(wave,[mapping[sid]for sid in chosen],mg.Guard("protect",log))
            req(core.chemistry.tick==want_tick+120 and len(ledger.records)==(want_tick+120)//10 and len(writer.rows)==want_rows,"equal fixed native replay lesson dose")
            post=panel(f"phase-{phase+1}-post",allctx);old=list(lastpanel);new=[k for k in pre if k not in lastpanel]
            acquired.update({k:bool(post[k]["exact"])for k in new})
            summaries.append(dict(phase=phase+1,pre_exact=sum(bool(v["exact"])for v in pre.values()),post_exact=sum(bool(v["exact"])for v in post.values()),old_before=sum(bool(pre[k]["exact"])for k in old),old_after=sum(bool(post[k]["exact"])for k in old),new_before=sum(bool(pre[k]["exact"])for k in new),new_after=sum(bool(post[k]["exact"])for k in new),retained_prior=sum(bool(lastpanel[k]["exact"]and post[k]["exact"])for k in old),retained_pre_old=sum(bool(pre[k]["exact"]and post[k]["exact"])for k in old),retained_pre_new=sum(bool(pre[k]["exact"]and post[k]["exact"])for k in new),original_retained=sum(acquired[k] and bool(post[k]["exact"])for k in post)))
            emit(dict(stage="phase_result",**summaries[-1],clock=core.chemistry.tick,owner=nr.digest(core)))
            lastpanel=post
        ledger.seal();risk.seal()
        emit(dict(stage="terminal",status="COMPLETE",seed=a.seed,arm=a.arm,train_ticks=2520,rows=len(writer.rows),captures=writer.fact_bank.counts(),phases=summaries,original_acquired_exact=sum(acquired.values()),original_retained=summaries[-1]["original_retained"],final_exact=summaries[-1]["post_exact"],eventful=sum(bool(r["ranks"]and r["ranks"][0]["eventful"])for r in lastpanel.values()),learned_EOS=sum(bool(r["actual"]["learned_eos"])for r in lastpanel.values()),final_owner=nr.digest(core),wall_s=time.monotonic()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,release_permitted=False))
    finally:
        if writer is not None:writer.close()
        owner.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--seed",type=int,choices=SEEDS,required=True);p.add_argument("--arm",choices=ARMS,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve()
    with a.out.open("x")as f:
        def emit(r):
            line=json.dumps(r,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n";req(f.tell()+len(line)<=700*1024**2,"bounded raw evidence");f.write(line);f.flush()
        try:
            with rb.scope()as pin:a.observer_pin=pin;run(a,emit)
        except BaseException as e:emit(dict(stage="terminal",status="FAIL",seed=a.seed,arm=a.arm,error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=="__main__":main()
