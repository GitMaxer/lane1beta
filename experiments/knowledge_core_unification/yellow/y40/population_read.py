"""Source-qualified same-owner native onset population geometry read ablation.

No sleep claim, held-target selection, external W fit, or inference override.
"""
import argparse,copy,hashlib,json,random,resource,time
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
SEEDS=(3719,3749)
ARMS=("population_read",)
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
        contexts=op.CONTEXTS[:4];events=tuple(e for e in events if e.context.literal in contexts and e.split in ("train","held_wrapper") or e.split=="negative");facts=tuple(f for f in facts if f.context.literal in contexts)
        writer=ol.OctWriter(core,events,facts,"q8");ledger=AcquisitionLedger();risk=FrozenMarginBank();onsets={};pairs={}
        def log(r):
            ledger.observe(r)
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
        for phase in range(2):
            guard=mg.Guard("protect",log)
            for wave in range(1+3*phase,4+3*phase):train(wave,[mapping[e.source_id]for e in op.schedule(events,wave)],guard)
            if phase==0:postA=panel("A",contexts[:2])
        req(core.chemistry.tick==1080 and len(ledger.records)==108 and len(writer.rows)==36,"actual pre-rehearsal four-context snapshot")
        # Freeze the proposal BEFORE held B reads and never choose from held.
        snapshot=copy.deepcopy(ledger);snapshot.seal();fr=copy.deepcopy(risk);fr.seal();bank=core.life.hippo.episodic
        validator=RepeatedProvenance(writer,bank,snapshot);qualified=set()
        for e in bank.episodes:
            status,p=validator.pin(e)
            if p is not None and validator.qualify(p.payload)[0]=="qualified_current_source":qualified.add(p.source)
        validator.seal();req(len(qualified)==36,"full actual current source inventory")
        W=core.spiking_language_loop.w_projector;rr=fr.risk(W,core.spiking_language_loop.token_ids,sorted(qualified));req(len(rr)==36,"actual scored training-only feature inventory")
        cand=sorted(fr._candidates);cols={t:i for i,t in enumerate(core.spiking_language_loop.token_ids)}
        emit(dict(stage="risk_snapshot",risk=rr,source_count=len(qualified),feature_bytes=fr.feature_bytes,projector_sha=nr.data_sha256(W),candidate_columns=[dict(token=t,weight=tensor(W[:,cols[t]]))for t in cand],execution_permitted=False))
        # Fit common direction only from actual earlier-context training ONSET
        # features, using no response targets, held features or current W.
        sources=sorted(rr);old=[s for s in sources if int(s.split("-")[1])<2]
        X=np.stack([np.frombuffer(fr._records[s].feature_bytes,np.float32)[384:512].astype(np.float64)for s in old])
        common=X.mean(0);common/=np.linalg.norm(common)
        sham=np.roll(common,1);sham-=float(sham@common)*common;sham/=np.linalg.norm(sham)
        emit(dict(stage="population_calibration",sources=old,source_feature_sha=[fr._records[s].feature_sha for s in old],common=tensor(torch.from_numpy(common)),sham=tensor(torch.from_numpy(sham)),execution_permitted=False))
        loop=core.spiking_language_loop;old_forward=loop.cortical_features
        req(len(old)==18 and abs(float(common@sham))<1e-12,"source-only calibration")
        def scope(mode):
            def modified(out, *args, **kw):
                feature=old_forward(out,*args,**kw);source=ctrl.event.source_id if ctrl.event else None
                selected=ctrl.selected;row=selected.receipt.row if selected is not None and selected.authority else None
                eligible=bool(out.language_onset and loop.last_spike_nonzero and row is not None and source is not None and ctrl.fact_permit is not None and writer.row_current(row)and writer.leaf_current(source)and writer.current_fact(source,ctrl.fact_permit))
                result=feature
                if eligible:
                    pop=feature[384:512].double();c=torch.from_numpy(common).to(pop);sh=torch.from_numpy(sham).to(pop)
                    residual=pop-(pop@c)*c;energy=float(pop.norm());res=float(residual.norm())
                    if energy>1e-12:
                        if mode=="remove_common":value=residual
                        elif mode=="uniform_energy":value=pop*(res/energy)
                        elif mode=="orthogonal_sham":
                            z=pop-(pop@sh)*sh;value=z*(res/float(z.norm())) if float(z.norm())>1e-12 else torch.zeros_like(z)
                        elif mode=="remove_common_unit":value=residual*(energy/res)if res>1e-12 else torch.zeros_like(residual)
                        elif mode=="zero_pop":value=torch.zeros_like(pop)
                        elif mode=="stock_repeat":value=pop
                        else:raise RuntimeError("mode")
                        result=feature.clone();result[384:512]=value.to(feature)
                emit(dict(stage="population_read",mode=mode,source=source,row=row,onset=bool(out.language_onset),eligible=eligible,actual_before=tensor(feature),actual_after=tensor(result),execution_permitted=False,target_input=False,tick=core.chemistry.tick))
                return result
            return modified
        held=[mapping[e.source_id]for e in events if e.split=="held_wrapper"]
        postB=panel("B",contexts);results={"B":postB}
        modes=("remove_common","uniform_energy","orthogonal_sham","remove_common_unit","zero_pop","stock_repeat")
        for mode in modes:
            with orig.ar.hook(loop,"cortical_features",scope(mode)):
                results[mode]=orig.panel(core,Flat,held,ids,nr,observe,GenerationCase,score_raw,mode,"fact",ctrl,emit,limit,max_tokens=2)
        fields=("actual","ranks","events","receipts","scoped","owner_after","sidecar_after")
        req(all(all(postB[k][f]==results["stock_repeat"][k][f]for f in fields)for k in postB),"exact stock read repeat")
        # unknown unsupported source and revoked known source must not acquire authority or transform.
        neg=[mapping[e.source_id]for e in events if e.split=="negative"]
        with orig.ar.hook(loop,"cortical_features",scope("remove_common")):
            noauth=orig.panel(core,Flat,neg,ids,nr,observe,GenerationCase,score_raw,"negative","fact",ctrl,emit,limit,max_tokens=2)
        revoked=held[0]["key"];receipt=writer.receipts[revoked][1];writer.registry.revoke(receipt.occurrence_id)
        emit(dict(stage="revocation",kind="query_context",source=revoked,receipt=receipt.occurrence_id))
        with orig.ar.hook(loop,"cortical_features",scope("remove_common")):
            rejected=orig.panel(core,Flat,[mapping[revoked]],ids,nr,observe,GenerationCase,score_raw,"revoked","fact",ctrl,emit,limit,max_tokens=2)
        req(all(not any(e["stage"]=="relation_selected"and e["authority"]for e in r["scoped"])for r in (*noauth.values(),*rejected.values())),"negative and revoked native authority")
        metrics={mode:dict(exact=sum(bool(r["exact"])for r in v.values()),old=sum(bool(r["exact"])for k,r in v.items()if int(k.split("-")[1])<2),new=sum(bool(r["exact"])for k,r in v.items()if int(k.split("-")[1])>=2),eventful=sum(bool(r["ranks"]and r["ranks"][0]["eventful"])for r in v.values()),retained=sum(bool(postB[k]["exact"]and r["exact"])for k,r in v.items()))for mode,v in results.items()}
        emit(dict(stage="terminal",status="COMPLETE",seed=a.seed,arm=a.arm,train_ticks=1080,rows=len(writer.rows),captures=writer.fact_bank.counts(),stock_repeat_exact=True,metrics=metrics,final_owner=nr.digest(core),wall_s=time.monotonic()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,release_permitted=False))
        return
    finally:
        if writer is not None:writer.close()
        owner.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--seed",type=int,choices=SEEDS,required=True);p.add_argument("--arm",choices=ARMS,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve()
    with a.out.open("x")as f:
        def emit(r):
            line=json.dumps(r,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n";req(f.tell()+len(line)<=600*1024**2,"bounded raw evidence");f.write(line);f.flush()
        try:
            with rb.scope()as pin:a.observer_pin=pin;run(a,emit)
        except BaseException as e:emit(dict(stage="terminal",status="FAIL",seed=a.seed,arm=a.arm,error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=="__main__":main()
