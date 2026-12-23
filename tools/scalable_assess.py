"""Audit one frozen fit, then optionally continue with plastic wake and real NREM."""
from collections import Counter
import time
import torch

from tools.scalable_reduce import paths, validate, unpack, validate_decoder


def compare(model, other):
    if (model["ledger"] != other["ledger"] or model["basis"]!=other["basis"]
            or model["ids"]!=other["ids"]):
        raise ValueError("Different training provenance")
    for k in ("active","counts"):
        if not torch.equal(model[k],other[k]):
            raise ValueError("Different token support")
    return {k:float((model[k]-other[k]).abs().max()) for k in ("gram","cross","W","unseen")}


def live_fingerprints(core, fingerprint) -> dict:
    loop=core.spiking_language_loop
    mesh=core.moe_cortex.synaptic_mesh
    return {name:fingerprint(*xs) for name,xs in dict(
        W=[loop.w_projector],E=[loop.mesh_vector_encoder],T=[loop.temporal_encoder],
        Z=[mesh.zone_connection_weights],R=[mesh.recurrent_connection_weights],
        fast=[c.w_ff.w_fast for c in core.moe_cortex.columns],
        slow=[c.w_ff.w_slow for c in core.moe_cortex.columns],
        fb_rec=[w for c in core.moe_cortex.columns for syn in (c.w_fb,c.w_rec)
                for w in (syn.w_slow,syn.w_fast)],
        synaptic_clock=[w for c in core.moe_cortex.columns for syn in (c.w_ff,c.w_fb,c.w_rec)
                        for w in (syn.u_syn,syn.eligibility,syn.tag,syn.z_pre,syn.z_post)]).items()}


def wake_residency(core, device, ordered):
    from contextlib import nullcontext
    from ziwago.cortex.column_accelerator import resident_synapses
    return (resident_synapses(core.moe_cortex.columns,device,host_matvec=not ordered,ordered=ordered)
            if device.type=="cuda" else nullcontext({}))


class PackedDecoder:
    """Teacher audit of a folded W. All unseen BPE columns share one weight.

    Count every copy in the partition function. For top-1 keep the first
    such column in vocabulary order. This never prunes a generation option.
    """
    def __init__(self,model):
        validate_decoder(model)
        active=model["active"]
        missing=len(model["ids"])-len(active)
        self.width=len(active)+int(missing>0)
        self.weights=model["W"]
        self.columns=active
        self.index=None
        self.group=None
        if missing:
            mask=torch.ones(len(model["ids"]),dtype=torch.bool,device=active.device)
            mask[active]=False
            first=mask.nonzero()[0,0]
            i=int((active<first).sum())
            self.columns=torch.cat((active[:i],first[None],active[i:]))
            self.weights=torch.cat((self.weights[:,:i],model["unseen"],self.weights[:,i:]),1)
            self.index=torch.full_like(mask,i,dtype=torch.long)
            self.index[self.columns]=torch.arange(self.width,device=active.device)
            self.group=i
            self.log_count=self.weights.new_tensor(missing).log()

    def predict(self,x,y):
        scores=x@self.weights
        pred=self.columns[scores.argmax(1)]
        target=y if self.index is None else self.index[y]
        truth=scores.gather(1,target[:,None]).squeeze(1)
        if self.group is not None:
            scores[:,self.group]+=self.log_count
        return pred,scores.logsumexp(1)-truth


def _measure(x,y,support,w,onset,eos):
    if isinstance(w,PackedDecoder):
        pred,nll=w.predict(x,y)
    else:
        logits=x @ w
        truth=logits.gather(1,y[:,None])
        pred=logits.argmax(1)
        nll=logits.logsumexp(1)-truth[:,0]
    groups={"all":torch.ones_like(y,dtype=torch.bool),"first":onset,
            "content":y!=eos,"seen_content":support[y] & (y!=eos)}
    counts={}
    for group,mask in groups.items():
        counts[group]=Counter(n=int(mask.sum()),top1=int((pred[mask]==y[mask]).sum()),
                              nll_sum=float(nll[mask].double().sum()),
                              predicted_eos=int((pred[mask]==eos).sum()))
    return counts,pred


def audit(a,io,model,core,weights):
    loop=core.spiking_language_loop
    old=loop.w_projector
    ids=model["ids"]
    lookup=loop.token_to_col
    supported=torch.zeros(len(ids),dtype=torch.bool)
    supported[model["active"]]=True
    for split in ("train","heldout"):
        totals={}
        n=live=0
        cursors={}
        first=None
        for path in paths(a.directory,split):
            if split=="train":
                name=path.relative_to(a.directory).as_posix()
                if name not in model["ledger"]:
                    continue
                if io.digest(path)!=model["ledger"][name]:
                    raise ValueError("Modified training shard")
            shard=io.load(path)
            lane=int(path.parent.name.split("-")[-1])
            ix,cursor=cursors.get(lane,(0,0))
            validate(shard,dict(model["plan"],split=split),ix,lane,cursor,io.key)
            cursors[lane]=ix+1,shard["cursor"]
            m=shard["fresh"]
            n+=len(m)
            live+=int(m.sum())
            start=torch.zeros_like(m)
            for _,_,chunk,lo,_ in shard["receipts"]:
                if chunk==0:
                    start[lo]=True
            if first is None:
                first=shard["x"][0]
            y=torch.tensor([lookup[t] for t in shard["y"].tolist()],dtype=torch.long)
            for sl in torch.arange(len(m))[m].split(128):
                for arm,w in [("initial",old),*weights.items()]:
                    result,pred=_measure(shard["x"][sl],y[sl],supported,w,start[sl],
                                         lookup[core.eos_token_id])
                    if arm=="initial":
                        initial=pred
                    s=totals.setdefault(arm,dict(changed=0))
                    s["changed"]+=int((initial!=pred).sum())
                    for group,v in result.items():
                        s.setdefault(group,Counter()).update(v)
        if split=="train" and live!=int(model["counts"].sum())+model.get("skipped_fresh",0):
            raise ValueError("Ledger total disagrees with training support")
        for arm,s in totals.items():
            for group,v in s.items():
                if group!="changed":
                    v["nll"]=v["nll_sum"]/v["n"] if v["n"] else None
            io.voice.record(stage="teacher",split=split,arm=arm,positions=n,fresh=live,metrics=s)


def rows_for(a,io,model,split):
    """Recover only examples actually captured, including their original split."""
    plan=model["plan"]
    for path in paths(a.directory,split):
        if split=="train" and path.relative_to(a.directory).as_posix() not in model["ledger"]:
            continue
        shard=io.load(path)
        keys={off:group for group,off,_,_,_ in shard["receipts"]}
        for row in io.records(a.source,split=split,start=shard["start"],rank=shard["rank"],world=plan["world"]):
            if row.cursor>shard["cursor"]:
                break
            if row.cursor in keys:
                if row.key!=keys.pop(row.cursor):
                    raise ValueError("Source provenance mismatch")
                yield row
        if keys:
            raise ValueError("Missing input records")


def free(a,io,core,model,arm,*,cohorts=None):
    from itertools import islice
    from unittest.mock import patch
    loop=core.spiking_language_loop
    if cohorts is None:
        cohorts={s:islice(rows_for(a,io,model,s),a.free) for s in ("train","heldout")}
    for split, rows in cohorts.items():
        ids=[]
        with core.evaluation_context():
            for row in rows:
                choices=[]
                actual=loop.step
                def traced(*args,**kwargs):
                    scores,out=actual(*args,**kwargs)
                    if loop.last_spike_nonzero:
                        torch.testing.assert_close(scores,loop.last_features@loop.w_projector)
                        choices.append(loop.token_ids[int(scores.topk(1).indices[0])])
                    return scores,out
                with patch.object(loop,"step",traced):
                    response=io.voice.generate(core,row.prompt,model["basis"]["cfg"],a.limit,continuous=True)
                gold=core.encode_text(row.answer)+[core.eos_token_id]
                if choices!=response["ids"]:
                    raise ValueError("A token selection did not match the full SLL output")
                ids.append(response["ids"]==gold)
                io.voice.record(stage="free",split=split,arm=arm,gold=gold,expected=row.answer,
                                exact=ids[-1],**response)
        io.voice.record(stage="free_summary",split=split,arm=arm,count=len(ids),exact=sum(ids))


def wake(a,io,core,model):
    """New training records only. Never merge pre/post adaptation statistics."""
    from ziwago.app.data import TokenizedDialogPair
    if model["plan"]["world"]!=1:
        raise ValueError("Adapt a single actor at the end of its ordered stream")
    from itertools import islice
    cursor=max(io.load(a.directory/name)["cursor"] for name in model["ledger"])
    fit_hash=io.digest(a.model)
    wave=1
    loop=core.spiking_language_loop
    mesh=core.moe_cortex.synaptic_mesh
    if a.resume_wake:
        state=io.load(a.resume_wake)
        if (state["format"]!="zsl-wake-1" or state["fit"]!=fit_hash or state["cursor"]<=cursor
                or state["wave"]<1 or state["source"]!=model["plan"]["source"]):
            raise ValueError("Incompatible live session")
        cursor,wave=state["cursor"],state["wave"]+1
        core.load_runtime_state(state.pop("runtime"))
        loop=core.spiking_language_loop
        mesh=core.moe_cortex.synaptic_mesh
        if (live_fingerprints(core,io.voice.fingerprint)!=state["weights"] or core.chemistry.tick!=state["tick"]
                or core.moe_cortex.global_clock_tick!=state["tick"]
                or len(core.life.replay)!=state["pending"] or loop.token_ids!=model["ids"]):
            raise ValueError("Live state did not reproduce saved weights, replay, vocabulary or clocks")
        io.voice.record(stage="live_restore",wave=wave-1,cursor=cursor,tick=state["tick"],
                        pending=state["pending"],weights_match=True)
        if a.use_rebase:
            from scalable_reduce import rebase_weights
            corrected=rebase_weights(io.load(a.use_rebase),io.digest(a.resume_wake),fit_hash,
                                     io.signature(core,model["basis"]["cfg"]),state["tick"],model["ids"])
            loop.w_projector.copy_(corrected)
            del corrected
            io.voice.record(stage="installed",rebase=io.digest(a.use_rebase),
                            projector=io.voice.fingerprint(loop.w_projector))
    pairs,rows,rejected=[],[],Counter()
    for row in io.records(a.source,split="train",start=cursor):
        y=core.encode_text(row.answer)
        if len(y)<2 or len(y)>model["plan"]["chunk"]:
            rejected["outside_flat_training_window"]+=1
            continue
        if model["plan"]["short"] and (len(row.answer)>32 or len(row.prompt)>100 or "\n" in row.prompt):
            rejected["pilot_length"]+=1
            continue
        pairs.append(TokenizedDialogPair(row.key,core.encode_text(row.prompt),y))
        rows.append(row)
        if len(pairs)==a.wake:
            break
    io.voice.record(stage="live_input",wave=wave,start=cursor,requested=a.wake,
                    offsets=[r.cursor for r in rows],skipped=dict(rejected))
    if len(pairs)!=a.wake:
        raise ValueError("Insufficient new experience")
    def track(phase):
        if a.track:
            old_rows=list(islice(rows_for(a,io,model,"train"),a.track))
            free(a,io,core,model,phase,cohorts={"old":old_rows,"new":rows[:a.track]})
    old=live_fingerprints(core,io.voice.fingerprint)
    track("pre_wake")
    t=time.perf_counter()
    from scalable_reduce import device_for
    device=device_for(a.wake_device)
    prep=model["basis"]["cfg"]["query_preparation_mode"]
    recovery=model["basis"]["cfg"]["recovery"] if a.wake_recovery else 0
    before_tick=core.chemistry.tick
    # Default to the host dot product. The device alternative must first
    # qualify against the host's rounding order, including short blocks.
    ordered=getattr(a,"wake_ordered",False)
    if ordered and device.type!="cuda":
        raise ValueError("Ordered projection requires CUDA")
    staging=wake_residency(core,device,ordered)
    with staging as residency:
        report=core.train_wave_with_neuromodulator_reward(
            pairs,wave_idx=wave,query_preparation_mode=prep,mesh_recovery_extra_windows=recovery)
    elapsed=time.perf_counter()-t
    after=live_fingerprints(core,io.voice.fingerprint)
    io.voice.record(stage="adapt",elapsed=elapsed,device=str(device),residency=residency,
                    query_preparation_mode=prep,wake_ordered=ordered,
                    ticks=core.chemistry.tick-before_tick,extra_windows_cap=recovery,
                    extra_windows=report["spiking_recovery_extra_windows"],
                    recovered=report["spiking_recovered_tokens"],
                    changes={k:old[k]!=v for k,v in after.items()},
                    pairs=len(pairs),updates=report["module_updates"],
                    events=report["spiking_mesh_winner_tokens"], silent=report["spiking_eventless_tokens"],
                    positions=sum(len(pair.response_ids)+1 for pair in pairs),
                    pending=len(core.life.replay),status=report["pair_training_status_counts"])
    if a.save_wake:
        if core.chemistry.tick!=core.moe_cortex.global_clock_tick:
            raise ValueError("Clock mismatch before live save")
        # Synchronous publication while the live tensors are quiescent.
        io.atomic(a.save_wake,dict(format="zsl-wake-1",source=model["plan"]["source"],
                   parent=io.digest(a.resume_wake) if a.resume_wake else None,
                   rebase=io.digest(a.use_rebase) if a.use_rebase else None,
                   fit=fit_hash,cursor=rows[-1].cursor,wave=wave,weights=after,
                   tick=core.chemistry.tick,pending=len(core.life.replay),wake_device=str(device),
                   wake_recovery=recovery,wake_ordered=ordered,
                   runtime=core.export_runtime_state(reuse_tensors=True)))
        io.voice.record(stage="live_save",wave=wave,cursor=rows[-1].cursor,tick=core.chemistry.tick,
                        bytes=a.save_wake.stat().st_size,sha256=io.digest(a.save_wake))
    track("post_wake")
    if not core.life.replay:
        return
    before=len(core.life.replay)
    core.chemistry.request_sleep()
    for i in range(1,int(core.life.cfg.replay_interval_ms)+3):
        core.life.tick(core,torch.zeros(core.life.n_input))
        if core.chemistry.tick!=core.moe_cortex.global_clock_tick:
            raise ValueError("Physiology and cortex diverged")
        if len(core.life.replay)<before:
            break
    io.voice.record(stage="nrem",ticks=i,phase=core.chemistry.phase,
                    replayed=before-len(core.life.replay),
                    changes={k:after[k]!=v for k,v in hashes().items()})
    track("nrem_probe")


@torch.no_grad()
def assess(a,io):
    model=io.load(a.model)
    if io.digest(a.source)!=model["plan"]["source"]:
        raise ValueError("Corpus changed")
    cfg=model["basis"]["cfg"]
    core=io.build_actor(cfg,getattr(a,"scene_profile",None))
    loop=core.spiking_language_loop
    loop.ensure_tokens(sorted(core._id_to_token_raw))
    if io.signature(core,cfg)!=model["basis"] or model["ids"]!=loop.token_ids:
        raise ValueError("Decoder, input or representation drift")
    weights={"fit":PackedDecoder(model)}
    for path in a.compare:
        other=io.load(path)
        io.voice.record(stage="compare",model=path.name,max_abs=compare(model,other))
        weights[path.name]=PackedDecoder(other)
    io.voice.record(stage="teacher_projection",columns=len(model["ids"]),
                    projected={arm:w.width for arm,w in weights.items()})
    audit(a,io,model,core,weights)
    weights.clear()
    if a.free or a.wake:
        loop.w_projector.copy_(unpack(model,"cpu"))
    if a.free:
        free(a,io,core,model,"fit")
    if a.wake:
        wake(a,io,core,model)
