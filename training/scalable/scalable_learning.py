"""Streaming local learning on physical SLL events. See docs/ZIWAGO_SCALABLE_LEARNING.md."""
from __future__ import annotations

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))

import argparse
from collections import defaultdict
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import uuid

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / "tools")))
import mesh_voice as voice
sys.path.insert(0, str(voice.ROOT))
from ziwago.app.scalable_corpus import records


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def key(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic(path, value, *, replace_owned=False):
    """Flush payload before publishing its name. No accidental replacement of evidence."""
    import torch
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with tmp.open("xb") as f:
        torch.save(value, f)
        f.flush()
        os.fsync(f.fileno())
    if path.exists() and not replace_owned:
        raise FileExistsError(path)
    os.replace(tmp, path)


def load(path):
    import torch
    data = torch.load(path, weights_only=True, map_location="cpu")
    if isinstance(data, dict) and "bank_pages" in data:
        from tools.scalable_pages import unpack
        return unpack(Path(path),data)
    return data


def protocol(a):
    return dict(width=a.width, columns=a.columns, seed=a.seed, representation="coincidence",
                query_preparation_mode="consistent", recovery=a.recovery, first_event=True)


def scene_data(loop):
    return dict(role_basis=loop.role_basis,partner_gate=loop.partner_gate)


def scene_digest(state):
    from ziwago.cognition.language.role_product import validate_product
    from ziwago.cognition.language.partner_trace import validate_gate
    b=state["role_basis"]
    validate_product(b)
    validate_gate(state["partner_gate"])
    return voice.fingerprint(b["center"],b["axis"],b["scale"],state["partner_gate"])


def build_actor(cfg, profile=None):
    """Keep calibration immutable for an entire feature epoch, including assess."""
    scene=cfg.get("onset_code")=="scene-continuity"
    if scene!=(profile is not None):
        raise ValueError("A scene epoch requires its exact --scene-profile")
    if scene:
        if digest(profile)!=cfg["profile_sha"]:
            raise ValueError("Scene profile changed")
        data=load(profile)
        if data["format"]!="mesh-voice-paired-1" or dict(data["cfg"],profile_sha=digest(profile))!=cfg:
            raise ValueError("Different capture configuration")
    core=voice.build(cfg)
    if scene:
        voice.restore(core,data,"native")
    return core


def signature(core, cfg):
    loop = core.spiking_language_loop
    params = [loop.w_projector]
    for col in core.moe_cortex.columns:
        params.extend([col.w_ff.w, col.w_rec.w] if hasattr(col,"w_rec") else [col.w_ff.w])
    root = voice.ROOT
    paths = sorted((root/"ziwago").rglob("*.py")) + [root/"tools"/"mesh_voice.py"]
    source = key([(p.relative_to(root).as_posix(), digest(p)) for p in paths])
    extra={}
    if cfg.get("onset_code")=="scene-continuity":
        extra["scene"]=scene_digest(scene_data(loop))
    return dict(**extra,cfg=cfg, architecture=loop.architecture_id, features=loop.d_features,
                source=source, vocab=key(loop.token_ids), tokenizer=core.tokenizer_sha256,
                frozen=voice.frozen(core), initial=voice.fingerprint(*params))


def episodes(core, row, limit, *, start_part=0):
    """Preserve every target BPE. A long record starts a continuation with the preceding context."""
    ids = core.encode_text(row.answer)
    if not ids or core.eos_token_id in ids:
        raise ValueError(f"Invalid content at {row.cursor}")
    if start_part < 0:
        raise ValueError("Negative continuation index")
    for i in range(start_part*limit,len(ids),limit):
        tokens = ids[i:i+limit]
        if i+limit >= len(ids):
            tokens = [*tokens, core.eos_token_id]
        cue = row.prompt
        if i:
            cue += "\n" + core.decode_tokens(ids[max(0,i-limit):i])
        yield cue, tokens


class Tape:
    """Hold only one shard. A silent position is counted, never imputed."""
    def __init__(self, core, keep):
        self.core, self.keep = core, keep
        self.x, self.targets, self.fresh, self.ticks = [], [], [], []
        self.buckets = defaultdict(list)
        self.receipts = []
        self.evidence = 0
        self.recorder = None

    def observe(self, loop, tid):
        return loop.last_spike_nonzero

    def receive(self, prompt, i, q, out, ids, scores, tid):
        import torch
        from ziwago.cognition.language.scalable_events import packets
        loop = self.core.spiking_language_loop
        frames = out.zone_event_frames
        clock = tuple(f.tick_id for f in frames)
        if (not clock or clock != loop.last_mesh_vector_tick_ids or
                self.core.moe_cortex.global_clock_tick != self.core.chemistry.tick
                or bool(out.language_onset) != (i==0) or list(ids)!=loop.token_ids):
            raise ValueError("Clock, onset or decoder mismatch")
        if self.keep:
            if self.recorder:
                self.recorder.append(clock)
            prev = torch.zeros(64) if i==0 else self.x[-1][64:128].clone()
            a, s, ff, spikes = packets(frames)
            self.buckets[len(clock)].append((len(self.x),a,s.int(),ff,spikes>0,prev,i==0))
        self.x.append(loop.last_features.detach().cpu().clone())
        self.targets.append(tid)
        self.fresh.append(bool(loop.last_spike_nonzero))
        self.ticks.append([clock[0],clock[-1],len(clock),loop.last_zonal_spike_count,loop.last_mesh_winner_count])
        if loop.last_spike_nonzero:
            self.evidence += 1

    def save(self):
        import torch
        events = []
        for rows in self.buckets.values():
            ix, *blocks, onset = zip(*rows)
            events.append([torch.tensor(ix), *[torch.stack(x) for x in blocks], torch.tensor(onset)])
        return dict(x=torch.stack(self.x), y=torch.tensor(self.targets), fresh=torch.tensor(self.fresh),
                    ticks=torch.tensor(self.ticks), events=events, receipts=self.receipts)


def capture(a):
    import torch
    cfg = protocol(a)
    profile=getattr(a,"scene_profile",None)
    if profile:
        cfg.update(query_preparation_mode="paired",onset_code="scene-continuity",profile_sha=digest(profile))
    core = build_actor(cfg,profile)
    loop = core.spiking_language_loop
    loop.ensure_tokens(sorted(core._id_to_token_raw))
    basis = signature(core,cfg)
    source = digest(a.source)
    plan = dict(source=source, split=a.split, world=a.world, group_size=a.group_size,
                short=a.short, chunk=min(a.chunk,core.dendritic_plateau_readout.max_pos-1),
                events=a.events, representation=key(basis))
    if a.mesh:
        plan["mesh"]=True
    d = a.directory / a.split / f"lane-{a.rank:05d}"
    d.mkdir(exist_ok=True, parents=True)
    cursor = 0
    index = 0
    for path in sorted(d.glob("*.pt")):
        old = load(path)
        if (old["plan"]!=plan or old["rank"]!=a.rank or old["index"]!=index
                or old["start"]!=cursor or path.name!=f"{index:09d}.pt"):
            raise ValueError("Incompatible or noncontiguous capture history")
        cursor = old["cursor"]
        index += 1
        del old
    voice.record(stage="ready", basis=basis, plan=plan, rank=a.rank, resumed=index)
    iterator = records(a.source, split=a.split, rank=a.rank, world=a.world, start=cursor)
    completed = 0
    while not a.shards or completed < a.shards:
        rows, rejected = [], 0
        for row in iterator:
            if a.short and (len(row.answer)>32 or len(row.prompt)>100 or "\n" in row.prompt):
                rejected += 1
                continue
            rows.append(row)
            if len(rows) == a.group_size:
                break
        if not rows:
            voice.record(stage="eof", source=source, cursor=cursor, filtered=rejected)
            break
        tape = Tape(core, a.events)
        start = time.perf_counter()
        # A transaction per independent lane window, with continuous physiology inside.
        if a.mesh:
            from scalable_mesh import MeshRecorder
            tape.recorder=MeshRecorder(core.moe_cortex.synaptic_mesh)
        with core.evaluation_context(), (tape.recorder.attached() if tape.recorder else nullcontext()):
            t = time.perf_counter()
            for row in rows:
                for j,(cue,tokens) in enumerate(episodes(core,row,plan["chunk"])):
                    lo=len(tape.x)
                    voice.collect(core,cfg,[(cue,"")],[tokens],tape,True,
                                  observer=tape.receive,emit_trace=False)
                    tape.receipts.append((row.key,row.cursor,j,lo,len(tape.x)))
            active = time.perf_counter()-t
        elapsed = time.perf_counter()-start
        if signature(core,cfg)!=basis:
            raise RuntimeError("Representation changed in frozen epoch")
        state = tape.save()
        if profile:
            state["scene"]=scene_data(loop)
        if tape.recorder:
            state["mesh"]=tape.recorder.export(state["events"])
        path = d/f"{index:09d}.pt"
        state.update(plan=plan,basis=basis,rank=a.rank,index=index,start=cursor,
                     cursor=rows[-1].cursor,filtered=rejected,ids=loop.token_ids,
                     E=loop.mesh_vector_encoder.cpu(),T=loop.temporal_encoder.cpu())
        atomic(path,state)
        voice.record(stage="capture", split=a.split, rank=a.rank, index=index,
                     cursor=rows[-1].cursor, pairs=len(rows), filtered=rejected,
                     positions=len(tape.x),fresh=tape.evidence,physical=sum(t[2] for t in tape.ticks),
                     active_sec=active,transaction_sec=elapsed-active,bytes=path.stat().st_size,
                     sha256=digest(path))
        completed += 1
        index += 1
        cursor = rows[-1].cursor


def verify_job():
    """Virtualenv shims and a worker coordinator can add two extra ancestors."""
    import ctypes
    import psutil
    in_job = ctypes.c_int()
    win = ctypes.windll.kernel32
    if not win.IsProcessInJob(ctypes.c_void_p(-1),None,ctypes.byref(in_job)) or not in_job.value:
        raise RuntimeError("Missing Windows Job Object")
    for proc in psutil.Process().parents():
        if any(Path(arg).name=="limited_run.py" for arg in proc.cmdline()):
            return
    raise RuntimeError("Missing limited_run.py ancestor")


def main():
    if os.name == "nt":
        verify_job()
    parser = argparse.ArgumentParser(description=__doc__)
    sp = parser.add_subparsers(dest="action",required=True)
    cap = sp.add_parser("capture")
    cap.add_argument("--source",type=Path,required=True)
    cap.add_argument("--seed",type=int,default=42)
    cap.add_argument("--width",type=int,default=256)
    cap.add_argument("--columns",type=int,default=2)
    cap.add_argument("--recovery",type=int,default=6)
    cap.add_argument("--split",choices=["train","heldout"],required=True)
    cap.add_argument("--world",type=int,default=1)
    cap.add_argument("--rank",type=int,default=0)
    cap.add_argument("--group-size",type=int,default=16)
    cap.add_argument("--chunk",type=int,default=64)
    cap.add_argument("--shards",type=int,default=0,help="additional shards, 0 to EOF")
    cap.add_argument("--short",action="store_true",help="explicit bounded pilot subset")
    cap.add_argument("--events",action="store_true",help="also retain physical frame buckets")
    cap.add_argument("--mesh",action="store_true",help="include initial state, chemistry and eligibility for sparse replay")
    fit = sp.add_parser("fit")
    fit.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    fit.add_argument("--out",type=Path,required=True)
    fit.add_argument("--resume",type=Path)
    fit.add_argument("--through",type=int,default=0,help="train on first N shards, 0 for all")
    fit.add_argument("--block-size",type=int,default=1024)
    fit.add_argument("--transitions",action="store_true",help="resume only on new BPE and their immediate successors")
    fit.add_argument("--protect",type=int,default=0,help="maximum old training events for measured margin retention")
    check = sp.add_parser("assess")
    check.add_argument("--model",type=Path,required=True)
    check.add_argument("--source",type=Path,required=True)
    check.add_argument("--compare",type=Path,nargs="*",default=[])
    check.add_argument("--free",type=int,default=0,help="free responses per split")
    check.add_argument("--limit",type=int,default=10)
    check.add_argument("--wake",type=int,default=0,help="new training pairs for plastic wake + NREM probe")
    check.add_argument("--wake-device",choices=("cpu","cuda"),default="cpu",
                       help="CUDA keeps FB/REC matrices and plasticity resident, gated matvec on CPU by default")
    check.add_argument("--wake-ordered",action="store_true",
                       help="qualify the reference FP32 reduction order and run the gated matvec on CUDA")
    check.add_argument("--wake-recovery",action="store_true",
                       help="reuse the capture budget of extra complete windows after a silent plastic token")
    check.add_argument("--save-wake",type=Path,help="save a separate live state before the sleep probe")
    check.add_argument("--resume-wake",type=Path,help="continue an ordered live stream, never merge its features into the old fit")
    check.add_argument("--use-rebase",type=Path,help="install a train-only W measured on this exact saved body")
    check.add_argument("--track",type=int,default=0,help="old and new free answers around wake and NREM")
    live = sp.add_parser("live", help="Stream training into one persistent organism, including sleep")
    live.add_argument("--source", type=Path, required=True)
    live.add_argument("--resume", action="store_true", help="Continue this directory's live.pt")
    live.add_argument("--extend", action="store_true", help="Allow new JSONL rows after the exact saved source prefix")
    live.add_argument("--waves", type=int, default=0, help="Additional waves, 0 to EOF")
    live.add_argument("--seconds", type=int, default=0, help="Soft wall budget between complete operations, 0 unlimited")
    live.add_argument("--revisit-windows", type=int, help="Deferred windows per completed sleep (default one group, 0 queues only)")
    live.add_argument("--recover-addresses", type=Path, help="Verified eventless manifest for a legacy parent snapshot")
    live.add_argument("--index-events", action="store_true", help="Verify and index the committed training prefix on resume")
    live.add_argument("--event-recall", action="store_true", help="Use addressed preparation on a new live lineage")
    live.add_argument("--retain-adaptation", action="store_true", help="Preserve the current ALIF offsets during live replies")
    live.add_argument("--bank-pages", action="store_true",
                      help="Persist immutable aligned bank pages alongside live.pt (keep its .banks directory)")
    live.add_argument("--selectivity-profile", type=Path,
                      help="Bind a training-only direction at its exact parent commit (use a fork)")
    live.add_argument("--save-every", type=int, default=16, help="Maximum waves between rolling saves")
    live.add_argument("--sleep-every", type=int, help="Request sleep every N waves, 0 disables scheduled sleep")
    live.add_argument("--sleep-on-backlog", action=argparse.BooleanOptionalAction, default=None,
                      help="Request sleep when new deferred windows fill the next revisit budget")
    live.add_argument("--replay-policy", choices=("preserve","fifo"),
                      help="Sleep before the replay bank can overflow (default), or allow native eviction")
    live.add_argument("--finish-cycle", action="store_true", help="Consolidate outstanding wake experience before returning")
    live.add_argument("--sleep-budget", type=int, help="Maximum physical ticks per sleep bout in this invocation")
    live.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    live.add_argument("--projector-device", choices=("cpu","cuda"), default="cpu",
                      help="Stage the one SLL token matrix for a wake group independently of cortical residency")
    live.add_argument("--ordered", action="store_true", help="Use the ordered CUDA projection")
    live.add_argument("--prompt", action="append", default=[], help="Generate a live reply after learning")
    live.add_argument("--reply-only", action="store_true", help="Resume for interaction without consuming new training data")
    live.add_argument("--limit", type=int, default=32, help="Maximum generated BPE per reply")
    for arg in ("seed","width","columns","recovery","group-size","chunk"):
        # None on resume inherits the saved setting. Explicit changes are checked.
        live.add_argument("--"+arg, type=int)
    for p in (cap,fit,check,live):
        p.add_argument("directory",type=Path)
    for p in (cap,check):
        p.add_argument("--scene-profile",type=Path,help="paired scene calibration, pinned for this epoch")
    a = parser.parse_args()
    if a.action=="capture":
        if a.mesh or a.scene_profile:
            a.events=True
        if a.group_size<1 or a.shards<0 or a.chunk<1:
            parser.error("Invalid shard or continuation size")
        capture(a)
    elif a.action=="fit":
        if (a.through<0 or a.block_size<1 or a.protect<0
                or ((a.protect or a.transitions) and not a.resume)):
            parser.error("Invalid reduction limits")
        from scalable_reduce import reduce
        reduce(a,sys.modules[__name__])
    elif a.action=="live":
        if (a.waves<0 or a.save_every<1 or (a.sleep_every is not None and a.sleep_every<0) or a.limit<1
                or a.seconds<0 or (a.revisit_windows is not None and a.revisit_windows<0)
                or (a.sleep_budget is not None and a.sleep_budget<1)):
            parser.error("Invalid live training, generation or sleep budget")
        if a.ordered and a.device!="cuda":
            parser.error("--ordered requires --device cuda")
        if a.extend and (not a.resume or a.reply_only):
            parser.error("--extend is for resuming training on a strictly appended corpus")
        if a.recover_addresses and (not a.resume or a.reply_only or a.extend):
            parser.error("--recover-addresses requires --resume on the unchanged training source")
        if a.selectivity_profile and (not a.resume or a.extend or a.recover_addresses):
            parser.error("--selectivity-profile requires --resume on the unchanged parent")
        if a.reply_only and (not a.resume or not a.prompt or a.waves):
            parser.error("--reply-only requires --resume and --prompt, without --waves")
        from scalable_live import run
        run(a,sys.modules[__name__])
    else:
        if a.free<0 or a.limit<1 or a.wake<0 or a.track<0:
            parser.error("Invalid evaluation limits")
        if a.wake_ordered and (not a.wake or a.wake_device!="cuda"):
            parser.error("--wake-ordered requires --wake N --wake-device cuda")
        if (a.track or a.save_wake or a.resume_wake or a.wake_device!="cpu" or a.wake_recovery) and not a.wake:
            parser.error("Live options require --wake N")
        if a.use_rebase and not a.resume_wake:
            parser.error("--use-rebase requires the exact --resume-wake parent")
        if a.save_wake and a.save_wake.exists():
            parser.error("Live output already exists")
        from scalable_assess import assess
        assess(a,sys.modules[__name__])


if __name__=="__main__":
    main()
