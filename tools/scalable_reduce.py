"""Distributed reducer for frozen representation epochs, one process per GPU."""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
import torch

from ziwago.cognition.language.local_projector import LocalProjector
from ziwago.cognition.language.scalable_events import encode


def device_for(name):
    if name == "cpu":
        return torch.device("cpu")
    if name != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    ordinal = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(ordinal)
    device = torch.device("cuda",ordinal)
    free, total = torch.cuda.mem_get_info(device)
    # Include existing desktop allocations. Shared Windows machines take a
    # smaller slice, also reserving space for the CUDA runtime and graphics.
    fraction = min(.25 if os.name=="nt" else .70, free/total-.25)
    if fraction <= 0:
        raise RuntimeError("Insufficient GPU headroom")
    torch.cuda.set_per_process_memory_fraction(fraction, ordinal)
    torch.backends.cuda.matmul.allow_tf32 = False
    print(json.dumps(dict(stage="gpu",device=torch.cuda.get_device_name(device),fraction=fraction,free=free,total=total)),
          flush=True)
    return device


def layout(shard, device):
    cfg = shard["basis"]["cfg"]
    from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
    # No physiology or mutable lane is reconstructed in a reducer.
    loop = CoincidenceLanguageLoop(SimpleNamespace(n_columns=cfg["columns"], n_in=64,
                                                   neurons_per_column=cfg["width"]))
    if cfg.get("onset_code")=="scene-continuity":
        from tools.scalable_learning import scene_digest
        scene=shard.get("scene")
        if not scene or scene_digest(scene)!=shard["basis"].get("scene"):
            raise ValueError("Scene calibration mismatch")
        loop.select_onset_code(cfg["onset_code"])
        loop.role_basis={k:v.to(device) for k,v in scene["role_basis"].items()}
        loop.partner_gate=scene["partner_gate"].to(device)
    elif "scene" in shard or "scene" in shard["basis"]:
        raise ValueError("Unexpected scene calibration")
    if loop.architecture_id!=shard["basis"]["architecture"]:
        raise ValueError("Unsupported event architecture")
    for name,k in (("mesh_vector_encoder","E"),("temporal_encoder","T")):
        if getattr(loop,name).shape!=shard[k].shape or not torch.isfinite(shard[k]).all():
            raise ValueError("Invalid shared encoder")
        setattr(loop,name,shard[k].to(device))
    return loop


def reencode(shard, device):
    x = shard["x"].to(device)
    fresh = shard["fresh"].to(device)
    if not shard["plan"]["events"]:
        return x, 0.
    loop = layout(shard,device)
    result = torch.zeros_like(x)
    seen = torch.zeros(len(x),dtype=torch.long)
    onsets = torch.zeros(len(x),dtype=torch.bool)
    for _,_,_,lo,_ in shard["receipts"]:
        onsets[lo]=True
    partner=None
    if loop.architecture_id==loop.SCENE:
        # Buckets are not in chronological order. Address each row by
        # its episode's observed onset, never another lane's last row.
        if not onsets[0]:
            raise ValueError("Missing initial scene boundary")
        rows=torch.arange(len(x),device=device)
        start=torch.where(onsets.to(device),rows,0).cummax(0).values
        partner=x[start,384:512].clone()
        partner[:,64:].neg_()
        partner.masked_fill_(((rows==start)|~fresh[start])[:,None],0)
    events=shard["events"]
    if shard["plan"].get("mesh"):
        from scalable_mesh import replay
        events=replay(shard,device)
    for ix,a,s,ff,sp,prev,onset in events:
        if (not torch.equal(onset,onsets[ix])
                or not (shard["ticks"][ix,2]==a.shape[1]).all()
                or prev[onset].count_nonzero()
                or not torch.equal(prev[~onset],shard["x"][ix[~onset]-1,64:128])):
            raise ValueError("Incorrect tick bucket, onset or cross-lane history")
        seen.index_add_(0,ix,torch.ones_like(ix))
        f, live = encode(loop,*[v.to(device) for v in (a,s,ff,sp,prev,onset)],
                         partner=None if partner is None else partner[ix.to(device)])
        if not torch.equal(live,fresh[ix.to(device)]):
            raise ValueError("Batch kernel changed event gate")
        result.index_copy_(0,ix.to(device),f)
    if not (seen==1).all():
        raise ValueError("Missing or repeated event")
    torch.testing.assert_close(result,x,atol=2e-6,rtol=2e-5)
    return result,float((result-x).abs().max())


def validate(shard, plan, index, rank, cursor, key):
    if (shard["plan"]!=plan or key(shard["basis"])!=plan["representation"]
            or key(shard["ids"])!=shard["basis"]["vocab"] or shard["rank"]!=rank
            or shard["index"]!=index or shard["start"]!=cursor or shard["cursor"]<=cursor):
        raise ValueError("Mixed epoch, wrong vocabulary or gap in the shard chain")
    n = len(shard["y"])
    if (shard["x"].shape!=(n,shard["basis"]["features"]) or shard["ticks"].shape!=(n,5)
            or not torch.equal(shard["fresh"],shard["ticks"][:,4]>0)
            or (shard["ticks"][:,0]>shard["ticks"][:,1]).any()
            or (shard["ticks"][1:,0]<=shard["ticks"][:-1,1]).any()):
        raise ValueError("Invalid event chronology")
    last, row, seg = 0, cursor, -1
    for group,off,j,lo,hi in shard["receipts"]:
        if (lo!=last or not lo<hi<=n or off<row or off>shard["cursor"]
                or j!=(seg+1 if row==off else 0)
                or (int(group[:16],16)%10==0)!=(plan["split"]=="heldout")
                or int(group[16:32],16)%plan["world"]!=rank):
            raise ValueError("Invalid ownership or episode boundary")
        last,row,seg = hi,off,j
    if row!=shard["cursor"] or last!=n or not n:
        raise ValueError("Truncated receipt list")


def paths(root, split, limit=0):
    files = sorted((root/split).glob("lane-*/*.pt"))
    if limit:
        files = files[:limit]
    if not files:
        raise ValueError(f"No {split} shards")
    return files


def transition_mask(shard, old_ids):
    """Novelty is defined by training support, never by a held-out label."""
    novel = torch.tensor([t not in old_ids for t in shard["y"].tolist()], dtype=torch.bool)
    selected = novel.clone()
    for _,_,_,lo,hi in shard["receipts"]:
        selected[lo+1:hi] |= novel[lo:hi-1]
    return selected & shard["fresh"]


def retain_old(a, io, old, result):
    """Compress tied unsupported rivals to one constraint; expand again for scoring."""
    from ziwago.cognition.language.selective_projector import protect
    import heapq
    # Bounded deterministic reservoir over old train events, no raw responses.
    heap=[]
    allowed={old["ids"][i] for i in old["active"].tolist()}
    for name in old["ledger"]:
        shard=io.load(a.directory/name)
        if shard["plan"]["split"]!="train":
            raise ValueError("Invalid protection source")
        for i in shard["fresh"].nonzero().flatten().tolist():
            token=int(shard["y"][i])
            if token not in allowed:
                continue
            k=io.key([name,i])
            if len(heap)<a.protect or k>heap[0][0]:
                heapq.heappush(heap,(k,shard["x"][i].clone(),token))
                if len(heap)>a.protect:
                    heapq.heappop(heap)
    if not heap:
        raise ValueError("Missing prior experience")
    cols=result["active"].tolist()
    if len(cols)<len(old["ids"]):
        used=set(cols)
        cols.append(next(i for i in range(len(old["ids"])) if i not in used))
    mapping={old["ids"][i]:j for j,i in enumerate(cols)}
    before=old["unseen"].expand(-1,len(cols)).clone()
    before[:,[mapping[t] for t in (old["ids"][i] for i in old["active"].tolist())]]=old["W"]
    proposed=result["unseen"].expand_as(before).clone()
    n=len(result["active"])
    proposed[:,:n]=result["W"]
    protected,info=protect(before,proposed,torch.stack([x for _,x,_ in heap]),
                           torch.tensor([mapping[t] for _,_,t in heap]))
    result["W"]=protected[:,:n].contiguous()
    if n<len(cols):
        result["unseen"]=protected[:,n:].contiguous()
    result["retention"]=info
    io.voice.record(stage="retention",**info)


def validate_decoder(model):
    ids = model["ids"]
    meta = model["basis"]
    support=model["active"]
    if (model["format"]!="zsl-1" or len(ids)!=len(set(ids)) or
            support.dtype!=torch.long or support.ndim!=1 or not len(support)
            or not torch.equal(support,support.unique(sorted=True))
            or int(support[0])<0 or int(support[-1])>=len(ids)
            or model["counts"].shape!=support.shape or not (model["counts"]>0).all()
            or model["unseen"].shape!=(meta["features"],1)
            or model["W"].shape!=(meta["features"],len(support))):
        raise ValueError("Invalid language model layout")
    if not torch.isfinite(model["W"]).all() or not torch.isfinite(model["unseen"]).all():
        raise ValueError("Invalid decoder weights")


def unpack(model, device):
    validate_decoder(model)
    w = model["unseen"].to(device).expand(-1,len(model["ids"])).clone()
    w[:,model["active"].to(device)] = model["W"].to(device)
    return w


def verify_chain(names, parts, previous):
    """Prove byte continuity using small per-rank receipts, not remote tensors."""
    cursors, ledger = {}, {}
    headers = {name:row for part in parts for name,row in part.items()}
    if sum(map(len,parts))!=len(names) or set(headers)!=set(names):
        raise ValueError("Duplicate or missing rank assignment")
    for name in names:
        lane,index,start,end,digest=headers[name]
        if (index,start)!=cursors.get(lane,(0,0)) or end<=start:
            raise ValueError("Gap between distributed shards")
        cursors[lane]=(index+1,end)
        ledger[name]=digest
    if not previous.items() <= ledger.items() or ledger==previous:
        raise ValueError("Changed, missing or already fully consumed input")
    return ledger


def rebase_weights(snapshot, parent, fit, basis, tick, ids):
    """Only W is carried over. Discard its feature statistics after a live update."""
    if (snapshot["format"]!="zsl-rebase-1" or snapshot["parent"]!=parent
            or snapshot["fit"]!=fit or snapshot["basis"]!=basis
            or snapshot["tick"]!=tick or snapshot["ids"]!=ids):
        raise ValueError("Rebase requires its exact decoder basis, parent, tick and fit")
    return unpack(dict(snapshot,format="zsl-1"),"cpu")


@torch.no_grad()
def reduce(a,io):
    import torch.distributed as dist
    device = device_for(a.device)
    world = int(os.environ.get("WORLD_SIZE",1))
    if world>1:
        dist.init_process_group("nccl" if device.type=="cuda" else "gloo")
    rank = dist.get_rank() if world>1 else 0
    files = paths(a.directory,"train",a.through)
    first = io.load(files[0])
    plan, ids, meta = first["plan"],first["ids"],first["basis"]
    if plan["split"]!="train" or a.out.exists():
        raise ValueError("Need training-only shards and a new output file")
    old = io.load(a.resume) if a.resume else None
    if old and (old["format"]!="zsl-1" or old["plan"]!=plan or old["ids"]!=ids):
        raise ValueError("Resume requires identical representation, full vocabulary and corpus")
    names = [p.relative_to(a.directory).as_posix() for p in files]
    done = old["ledger"] if old else {}
    if world>1:
        hashes = [None]*world
        dist.all_gather_object(hashes,io.key([names,plan,done,io.digest(a.resume) if old else None]))
        if len(set(hashes))!=1:
            raise ValueError("Ranks disagree on inputs")
    if old and old.get("retention") and not a.protect:
        raise ValueError("Resuming protected weights requires refreshing retention")
    old_ids={ids[i] for i in old["active"].tolist()} if old else set()
    acc = LocalProjector(meta["features"],ids,device=device)
    start=time.perf_counter()
    headers, counter = {},Counter()
    err=0.
    for j,path in enumerate(files):
        rel=names[j]
        lane=int(path.parent.name.split("-")[-1])
        idx=int(path.stem)
        if path.name!=f"{idx:09d}.pt" or not 0<=lane<plan["world"]:
            raise ValueError("Unexpected lane or shard")
        # Each rank owns disjoint blocks. Only the aggregate crosses devices.
        if j%world==rank:
            shard=first if j==0 else io.load(path)
            cursor=shard["start"]
            validate(shard,plan,idx,lane,cursor,io.key)
            headers[rel]=(lane,idx,cursor,shard["cursor"],io.digest(path))
            if not all(torch.equal(first[k],shard[k]) for k in ("E","T")):
                raise ValueError("Encoder drift")
            if rel not in done:
                x,diff = reencode(shard,device)
                err=max(err,diff)
                mask=transition_mask(shard,old_ids) if a.transitions else shard["fresh"]
                counter["credited"]+=acc.observe_batch(x,shard["y"],mask)
                counter["fresh"]+=int(shard["fresh"].sum())
                counter["positions"]+=len(x)
                counter["new_shards"]+=1
            del shard
    if world>1:
        parts=[None]*world
        dist.all_gather_object(parts,headers)
    else:
        parts=[headers]
    ledger=verify_chain(names,parts,done)
    if world>1:
        for x in (acc.gram,acc.cross,acc.counts):
            dist.reduce(x,0)
        reports=[None]*world
        dist.all_gather_object(reports,(counter,err))
        counter=sum((c for c,_ in reports),Counter())
        err=max(v for _,v in reports)
        dist.destroy_process_group()
        if rank:
            return
    if old:
        # Add history once, after reduction. Reducing the resumed accumulator
        # on every rank would count the old corpus world times.
        active=old["active"].to(device)
        acc.gram.add_(old["gram"].to(device))
        acc.cross.index_add_(1,active,old["cross"].to(device))
        acc.counts.index_add_(0,active,old["counts"].to(device))
    if device.type=="cuda":
        torch.cuda.synchronize()
    accumulated=time.perf_counter()
    active,fitted,unseen=acc.solve_support(block_size=a.block_size)
    if device.type=="cuda":
        torch.cuda.synchronize()
    solved=time.perf_counter()
    result=dict(format="zsl-1",ids=ids,basis=meta,plan=plan,ledger=ledger,active=active.cpu(),
                gram=acc.gram.cpu(),cross=acc.cross[:,active].cpu(),counts=acc.counts[active].cpu(),
                ridge=acc.ridge,W=fitted.cpu(),unseen=unseen.cpu())
    result["skipped_fresh"]=(old.get("skipped_fresh",0) if old else 0)+counter["fresh"]-counter["credited"]
    result["update"]=dict(transitions=a.transitions, protect=a.protect, previous=io.digest(a.resume) if old else None)
    if a.protect:
        retain_old(a,io,old,result)
    io.atomic(a.out,result)
    io.voice.record(stage="reduce", **counter, world=world,device=str(device),max_feature_delta=err,
                    positions_in_stats=int(acc.counts.sum()), supported=len(active),vocab=len(ids),
                    accumulation_sec=accumulated-start,solve_sec=solved-accumulated,ledger=len(ledger),
                    peak_cuda_allocated=torch.cuda.max_memory_allocated() if device.type=="cuda" else 0,
                    output_bytes=a.out.stat().st_size,sha256=io.digest(a.out))
