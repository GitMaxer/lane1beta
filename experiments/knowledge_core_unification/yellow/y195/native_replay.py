"""Matched actual awake rehearsal, full vocabulary versus shortlist.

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
from selection import choose,margins
from bounded_utility import choose as full_choose
from projector_capture import pack_chunk
from native_recovery_guard_v2 import Guard
from probe_recovery import recover_actual_probe
from pair_probe import recover_pair
from projector_guard import sha
from global_select import optimize
from order import schedule
from comparison_digest import owner_comparison
SEEDS=(3803,3809)
ARMS=("historical_sorted_recovered",)
def req(v,m):
    if not v:raise RuntimeError(m)
def run(a,emit):
    req(a.arm=="historical_sorted_recovered","fixed recovered-source experiment")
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
        contexts=op.CONTEXTS[:4];events=tuple(e for e in events if e.context.literal in contexts and e.split in ("train","held_wrapper"));facts=tuple(f for f in facts if f.context.literal in contexts)
        writer=ol.OctWriter(core,events,facts,"q8");ledger=AcquisitionLedger();risk=FrozenMarginBank();onsets={};pairs={};history={};history_receipts={};last=[None]
        def log(r):
            ledger.observe(r)
            if r["stage"]=="relation_token_result":last[0]=r
            if r["stage"]=="margin_guard":
                sid=r["lesson_id"].split("-",2)[2];w=int(r["lesson_id"].split("-")[0][4:]);pos=0 if r["role"]=="ONSET"else 1
                if w<=6:
                    prev=last[0];req(prev["source"]==sid and prev["pos"]==pos and prev["eventful"],"actual scored source position")
                    raw=base64.b64decode(prev["score_f32_b64"],validate=True);req(hashlib.sha256(raw).hexdigest()==prev["score_f32_sha256"],"actual score SHA")
                    e=-torch.softmax(torch.from_numpy(np.frombuffer(raw,dtype=np.float32).copy()),dim=0);e[r["target"]]+=1.
                    req(hashlib.sha256(e.numpy().tobytes()).hexdigest()==r["native_error_sha"],"actual native CE error")
                    def decode(f):
                        v=base64.b64decode(f["b64"],validate=True);req(hashlib.sha256(v).hexdigest()==f["sha256"],"actual feature SHA")
                        return np.frombuffer(v,dtype=np.float32).astype(np.float64)
                    history.setdefault(sid,{})[pos]=(decode(r["feature"]),decode(r["projected"]),e.numpy().copy(),r["gain"],r["target"])
                    if pos==0:history_receipts[sid]=r["feature"]
            if r["stage"]=="margin_guard"and r["role"]=="ONSET":onsets[r["lesson_id"]]=r
            if r["stage"]=="native_pair_credit":pairs[r["lesson_id"]]=r
            emit(r)
        train_ctrl=ol.OctQuery(core,writer,"context",log);ctrl=ol.OctQuery(core,writer,"fact",emit)
        emit(dict(stage="start",seed=a.seed,arm=a.arm,regime="q8",geometry_version=ol.VERSION,owner=nr.digest(core),source=orig.ar.RUNTIME,observer_repair=a.observer_pin,cases=[mapping[e.source_id]for e in events],source_declaration=[e.declare()for e in events],fact_declaration=[dict(source_id=f.source_id,group=f.group,raw=f.raw.decode(),giver=vars(f.giver),receiver=vars(f.receiver),context=vars(f.context))for f in facts],execution_permitted=False))
        emit(dict(stage="comparison_anchor",label="initial",clock=core.chemistry.tick,**owner_comparison(core)))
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
            if wave<=6:emit(dict(stage="comparison_anchor",label=f"wave{wave}",clock=core.chemistry.tick,**owner_comparison(core)))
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
        rr_projector=nr.data_sha256(W)
        cand=sorted(fr._candidates);cols={t:i for i,t in enumerate(core.spiking_language_loop.token_ids)}
        emit(dict(stage="risk_snapshot",risk=rr,source_count=len(qualified),feature_bytes=fr.feature_bytes,projector_sha=nr.data_sha256(W),candidate_columns=[dict(token=t,weight=tensor(W[:,cols[t]]))for t in cand],execution_permitted=False))
        sources=sorted(rr);req(set(sources)==set(history)and all(set(v)=={0,1}for v in history.values()),"all actual qualified training probes and positions")
        X=np.stack([history[s][0][0]for s in sources]);M=W.detach()[:,[cols[t]for t in cand]].double().numpy();S=X@M
        yy=np.array([cand.index(history[s][0][4])for s in sources]);req(np.max(np.abs(margins(S,yy)-[rr[s]["margin"]for s in sources]))<1e-10,"exact qualified current W score margins")
        D=np.stack([sum(g*np.outer(X@z,e[[cols[t]for t in cand]].astype(np.float64))for _,z,e,g,_ in history[s].values())for s in sources])
        proposed=choose(sources,S,yy,D,[int(s.split("-")[1])for s in sources])
        emit(dict(stage="benefit_snapshot",proposal=proposed,source_count=len(sources),execution_permitted=False))
        # Exact common-time actual W, same anchor in both arms. Chunk columns
        # for bounded archives and bounded FP64 memory; no output label features.
        req(list(core.spiking_language_loop.token_ids)==ids and tuple(W.shape)==(516,50257),"exact full native projector token order")
        Sfull=np.empty((len(sources),len(ids)),np.float64)
        for left in range(0,len(ids),4096):
            right=min(left+4096,len(ids));chunk=W.detach()[:,left:right].contiguous()
            emit(dict(stage="full_projector_chunk",left=left,right=right,weight=pack_chunk(chunk,left,right),execution_permitted=False))
            Sfull[:,left:right]=X@chunk.double().numpy()
        req(nr.data_sha256(W)==rr_projector,"unchanged common-time full native projector")
        yfull=np.array([history[s][0][4]for s in sources])
        req(np.max(np.abs(Sfull[:,cand]-S))<1e-10,"full and original shortlisted common-time scores")
        C=np.array([[(X@history[s][p][1])*history[s][p][3]for p in (0,1)]for s in sources]).transpose(0,2,1)
        E=np.array([[history[s][p][2]for p in(0,1)]for s in sources],dtype=np.float64)
        full=full_choose(sources,Sfull,yfull,C,E,[int(s.split("-")[1])for s in sources],[0,1],6,cand)
        emit(dict(stage="full_benefit_snapshot",proposal=full,source_count=len(sources),projector_sha=rr_projector,execution_permitted=False))
        del Sfull,C,E,chunk
        # Current actual TRAIN source-only probes, before held B.
        def qualify():
            bank=core.life.hippo.episodic;v=RepeatedProvenance(writer,bank,snapshot);now={}
            for ep in bank.episodes:
                status,pin=v.pin(ep)
                if pin is not None and v.qualify(pin.payload)[0]=="qualified_current_source":now[pin.source]=pin
            v.seal();req(set(now)==qualified,"all current original source inventory");return now
        pins=qualify();probes={};loop=core.spiking_language_loop
        for sid,pin in sorted(pins.items()):
            acq=ledger.records[pin.payload["learning_receipt"]["pair_id"]]
            outcome=recover_actual_probe(core,Flat,mapping[sid],2,acq,writer,ctrl,nr,observe,GenerationCase,score_raw,orig,tensor,emit,limit,ids)
            req(outcome is not None,"complete real current source feature, no historical fallback")
            x,rc=outcome;feature=rc["feature"];kind="actual_current_training_probe"
            probes[sid]=dict(x=x,target=pin.target[0],row=pin.row,feature_sha=feature["sha256"],kind=kind)
            emit(dict(stage="all_rival_probe",phase=2,source=sid,target=pin.target[0],row=pin.row,pair_id=acq.pair_id,feature=feature,kind=kind,execution_permitted=False))
        req(set(qualify())==qualified and nr.data_sha256(loop.w_projector)==rr_projector,"exact current source-only evaluation restore")
        # Exact preheld CURRENT source Q; historical actual teacher directions only.
        q=6
        Q=np.stack([probes[s]["x"] for s in sources])
        Scur=np.empty((len(sources),len(ids)),np.float64)
        for left in range(0,len(ids),4096):
            right=min(left+4096,len(ids));Scur[:,left:right]=Q@W.detach()[:,left:right].double().numpy()
        Ccur=np.array([[(Q@history[s][p][1])*history[s][p][3]for p in (0,1)]for s in sources]).transpose(0,2,1)
        Ecur=np.array([[history[s][p][2]for p in(0,1)]for s in sources],dtype=np.float64)
        groups=[int(s.split("-")[1])for s in sources]
        current=full_choose(sources,Scur,yfull,Ccur,Ecur,groups,[0,1],6,cand)
        optimum=optimize(sources,Scur,yfull,Ccur,Ecur,groups,cand,full["chosen"],current["chosen"],quota=q)
        pools=[[s for s in optimum["optimum"]if int(s.split("-")[1])==c]for c in (0,1)]
        chosen=schedule(full["chosen"],optimum["optimum"],"historical_sorted")
        req(len(chosen)==len(set(chosen))==2*q and all(len(p)==q for p in pools),"exact balanced current selection")
        # Always pick omitted input-only cue deterministically per group; q6 has no padding.
        padding=[min(s for s in sources if int(s.split("-")[1])==c and s not in chosen)for c in (0,1)]if q==5 else []
        emit(dict(stage="current_global_snapshot",quota=q,current_greedy=current,optimum=optimum,projector_sha=rr_projector,source_feature_sha={s:probes[s]["feature_sha"]for s in sources},execution_permitted=False))
        emit(dict(stage="selection",arm=a.arm,chosen=chosen,padding=padding,source_risks=[rr[s]["risk"]for s in chosen],context_counts={str(c):q for c in (0,1)},selection_preheld=True,seed=a.seed,original_order=full["chosen"],optimum_subset=optimum["optimum"],order_rule=a.arm))
        del Scur,Ccur,Ecur,Q
        limit()
        for sid,pin in sorted(qualify().items()):
            acq=ledger.records[pin.payload["learning_receipt"]["pair_id"]]
            recover_pair(core,Flat,mapping[sid],"pre",acq,writer,ctrl,nr,observe,GenerationCase,score_raw,orig,tensor,emit,limit,ids)
        req(set(qualify())==qualified and nr.data_sha256(loop.w_projector)==rr_projector,"exact paired pre-rehearsal restore")
        postB=panel("B",contexts)
        req(set(qualify())==qualified and nr.data_sha256(loop.w_projector)==rr_projector and all(writer.leaf_current(sid)for sid in chosen),"current source before actual rehearsal")
        emit(dict(stage="comparison_anchor",label="predose",clock=core.chemistry.tick,**owner_comparison(core)))
        emit(dict(stage="projector_chain_anchor",phase=2,weight_sha=sha(loop.w_projector),logical_sha=rr_projector,shape=list(loop.w_projector.shape),execution_permitted=False))
        train(7,[mapping[sid]for sid in chosen],Guard("recovered_floor",log,writer,probes,2))
        req(core.chemistry.tick==1080+20*q and len(ledger.records)==108+2*q and len(writer.rows)==36,"actual native teacher dose")
        prepad=nr.data_sha256(loop.w_projector);pad_records=[];fact_before=writer.fact_bank.counts();rows_before=writer._digest_rows()
        if padding:
            for sid in padding:
                x=core.compute_stimulus_vec64(list(mapping[sid]["prompt_ids"])).detach().clone()
                c0=core.chemistry.tick
                for j in range(1,11):
                    core.life.tick(core,x,hippocampal_learning_override=False)
                    req(core.chemistry.is_awake and core.chemistry.tick==c0+j,"actual awake sensory-only padding tick")
                pad_records.append(dict(source=sid,input=tensor(x),start=c0+1,end=core.chemistry.tick))
        req(core.chemistry.tick==1200 and len(ledger.records)==108+2*q and len(writer.rows)==36 and fact_before==writer.fact_bank.counts() and rows_before==writer._digest_rows() and prepad==nr.data_sha256(loop.w_projector),"same physical budget, no sensory target/owner-row/W writes")
        emit(dict(stage="dose_padding",records=pad_records,clock=core.chemistry.tick,teacher_ticks=20*q,sensory_ticks=120-20*q,projector_sha=prepad,fact_counts=fact_before,sidecar=rows_before,owner=nr.digest(core),execution_permitted=False))
        snapshot=copy.deepcopy(ledger);snapshot.seal()
        postW=nr.data_sha256(loop.w_projector)
        for sid,pin in sorted(qualify().items()):
            acq=ledger.records[pin.payload["learning_receipt"]["pair_id"]]
            recover_pair(core,Flat,mapping[sid],"post",acq,writer,ctrl,nr,observe,GenerationCase,score_raw,orig,tensor,emit,limit,ids)
        req(set(qualify())==qualified and nr.data_sha256(loop.w_projector)==postW,"exact paired post-rehearsal restore")
        final=panel("rehearsal",contexts);ledger.seal();risk.seal()
        old=list(postA);new=[k for k in postB if k not in postA]
        def metrics(p):
            return dict(old=sum(bool(p[k]["exact"])for k in old),new=sum(bool(p[k]["exact"])for k in new),all=sum(bool(p[k]["exact"])for k in old+new),retained_A=sum(bool(postA[k]["exact"]and p[k]["exact"])for k in old),retained_B_old=sum(bool(postB[k]["exact"]and p[k]["exact"])for k in old),retained_B_new=sum(bool(postB[k]["exact"]and p[k]["exact"])for k in new),old_recovered_from_B=sum(bool(not postB[k]["exact"]and p[k]["exact"])for k in old),new_recovered_from_B=sum(bool(not postB[k]["exact"]and p[k]["exact"])for k in new),eventful=sum(bool(p[k]["ranks"]and p[k]["ranks"][0]["eventful"])for k in old+new),learned_EOS=sum(bool(p[k]["actual"]["learned_eos"])for k in old+new))
        emit(dict(stage="terminal",status="COMPLETE",seed=a.seed,arm=a.arm,train_ticks=1080+20*q,physical_ticks=1200,sensory_padding_ticks=120-20*q,rows=len(writer.rows),captures=writer.fact_bank.counts(),A_exact=sum(bool(r["exact"])for r in postA.values()),B=metrics(postB),final=metrics(final),chosen=chosen,final_owner=nr.digest(core),wall_s=time.monotonic()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,release_permitted=False))
    finally:
        if writer is not None:writer.close()
        owner.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--seed",type=int,choices=SEEDS,required=True);p.add_argument("--arm",choices=ARMS,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve()
    with a.out.open("x")as f:
        def emit(r):
            line=json.dumps(r,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n";req(f.tell()+len(line)<=650*1024**2,"bounded raw evidence");f.write(line);f.flush()
        try:
            with rb.scope()as pin:a.observer_pin=pin;run(a,emit)
        except BaseException as e:emit(dict(stage="terminal",status="FAIL",seed=a.seed,arm=a.arm,error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=="__main__":main()
