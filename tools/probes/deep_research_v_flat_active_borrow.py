#!/usr/bin/env python3
"""Actual native contact frames and lazy dense active-column drive; no default."""
from __future__ import annotations
import argparse,json,sys,tempfile,time
from pathlib import Path
from contextlib import contextmanager
from functools import wraps
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from tools.probes.deep_research_v_full_resource_homeostasis_stress import archive
from ziwago.research.native_continual import SequenceCase,score_closed_loop
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair
from ziwago.research.active_drive_borrow import ActiveDriveBorrow
from ziwago.research.pdsr_lazy_projection import PDSRLazyProjection,contact_view
from ziwago.core.synapse import GenesisSynapse
@contextmanager
def observe(core,arm,rows,frames,stats,pdsr=False,contact_only=False):
    cls=type(core.moe_cortex);step=cls.step
    native=GenesisSynapse.drive;borrow=GenesisSynapse.borrow_drive_weight;advance=GenesisSynapse.advance_time
    known={id(c.w_ff):i for i,c in enumerate(core.moe_cortex.columns)}
    owners={}
    @wraps(native)
    def watch(s,x,*args,**kw):
        if id(s) not in known:return native(s,x,*args,**kw)
        t=time.perf_counter_ns()
        if arm=="candidate" and ((pdsr and s.enable_block_sparse) or (not pdsr and not s.enable_block_sparse and not s.enable_het_syn)):
            o=owners.get(id(s))
            if o is None:o=PDSRLazyProjection(s) if pdsr else ActiveDriveBorrow(s,native_drive=native);owners[id(s)]=o
            result=o.drive(x,*args,**kw)
        else:result=native(s,x,*args,**kw)
        end=time.perf_counter_ns();out=result[0] if isinstance(result,tuple) else result
        rows.append(dict(kind="drive",owner=known[id(s)],input_sha=data_sha256(x),out_sha=data_sha256(out),gate_sha=data_sha256(result[1]) if isinstance(result,tuple) else None,ns=end-t,admitted=id(s) in owners))
        return result
    @wraps(borrow)
    def watch_borrow(s):
        if id(s) not in known:return borrow(s)
        t=time.perf_counter_ns()
        try:result=(contact_view(owners[id(s)]) if contact_only else owners[id(s)].borrow()) if id(s) in owners else borrow(s)
        except RuntimeError:
            rows.append(dict(kind="borrow",owner=known[id(s)],out_sha=None,ns=time.perf_counter_ns()-t,admitted=id(s) in owners));raise
        end=time.perf_counter_ns()
        rows.append(dict(kind="borrow",owner=known[id(s)],out_sha=data_sha256(result) if isinstance(result,torch.Tensor) else None,ns=end-t,admitted=id(s) in owners))
        return result
    @wraps(advance)
    def watch_advance(s,*args,**kw):
        if id(s) in owners:owners[id(s)].invalidate()
        return advance(s,*args,**kw)
    @wraps(step)
    def watch_step(self,*args,**kw):
        v=step(self,*args,**kw)
        if self is core.moe_cortex:
            for f in v.zone_event_frames:
                if f.cell_contacts is not None:
                    c=f.cell_contacts
                    frames.append(dict(sha=data_sha256(c),zones=len(c),rows=sum(len(r[0]) for r in c.values()),nonzero=sum(int(r[1].count_nonzero()) for r in c.values())))
        return v
    GenesisSynapse.drive=watch;GenesisSynapse.borrow_drive_weight=watch_borrow;GenesisSynapse.advance_time=watch_advance;cls.step=watch_step
    try:yield
    finally:
        GenesisSynapse.drive=native;GenesisSynapse.borrow_drive_weight=borrow;GenesisSynapse.advance_time=advance;cls.step=step
        stats.update({k:sum(getattr(o,k,0) for o in owners.values()) for k in ("drives","sparse","full","borrows","materializations","positions","full_positions","projections","silent_refusals","contact_borrows","contact_rows","contact_materialized_positions")})
        for o in owners.values():o.invalidate()
@torch.no_grad()
def run(path,seed,arm,contacts,pdsr=False,contact_only=False):
    with tempfile.TemporaryDirectory(prefix="lane-flat-lazy-borrow-") as directory:
        core=construct(path,seed,Path(directory),False);core.life.cfg.homeostasis_interval_ms=4
        try:
            core.moe_cortex.capture_cell_contacts=contacts
            initial=core.export_runtime_state();anchor=data_sha256(initial);core.episodic_token_evidence_enabled=True
            rows=[];frames=[];waves=[];stats={}
            with observe(core,arm,rows,frames,stats,pdsr,contact_only):
                for wave,facts in enumerate(((("comb","red"),("jug","blue"),("tray","green"),("hook","white")),(("badge","red"),("towel","blue"),("glove","green"),("ruler","white"))),1):
                    pairs=[TokenizedDialogPair("native-lazy-borrow",core.encode_text(f"A {v} sticker marks the {o}. What color?"),core.encode_text(v)) for o,v in facts]
                    start=core.chemistry.tick
                    s=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=["spiking","hippocampus"])
                    waves.append(dict(wave=wave,ticks=core.chemistry.tick-start,updates=s["spiking_token_updates"],details=archive(core,False),projector_sha256=data_sha256(core.spiking_language_loop.w_projector)))
                cases=tuple(SequenceCase(f"{seed}:{o}:{v}",f"{seed}:{o}:{v}",f"The {o} wears a {v} sticker. Name its color.","old_holdout",tuple(core.encode_text(v))+(core.eos_token_id,)) for o,v in (("pocket","red"),("shelf","blue"),("mug","green"),("brush","white")))
                result=score_closed_loop(core,cases,max_tokens=3)
                core.load_runtime_state(initial,remove_missing_attributes=True)
                if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("native owner rollback mismatch")
            return dict(seed=seed,arm=arm,contacts=contacts,rows=rows,frames=frames,waves=waves,report=result,stats=stats)
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--pdsr",action="store_true");q.add_argument("--contact-only",action="store_true");a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    rr=[];groups={}
    for contacts in ((True,) if a.contact_only else (False,True)):
        x,y=[run(a.assets,3967,arm,contacts,a.pdsr,a.contact_only) for arm in ("native","candidate")];rr.extend((x,y))
        equal=lambda r,s:all(r.get(k)==s.get(k) for k in ("kind","owner","input_sha","out_sha","gate_sha"))
        def ns(v,kind):return sum(r["ns"] for r in v["rows"] if r["kind"]==kind)
        groups[str(contacts)]=dict(total_rows=len(y["rows"]),exact_drive_rows=sum(equal(r,s) for r,s in zip(x["rows"],y["rows"],strict=True) if r["kind"]=="drive"),exact_non_silent_borrow_rows=sum(equal(r,s) for r,s in zip(x["rows"],y["rows"],strict=True) if r["kind"]=="borrow" and s["out_sha"] is not None),exact_rows=sum(equal(r,s) for r,s in zip(x["rows"],y["rows"],strict=True)),native_drive_ns=ns(x,"drive"),candidate_drive_ns=ns(y,"drive"),native_borrow_ns=ns(x,"borrow"),candidate_borrow_ns=ns(y,"borrow"),contact_frames=len(y["frames"]),exact_contact_frames=sum(r==s for r,s in zip(x["frames"],y["frames"],strict=True)),actual_contact_rows=sum(r["rows"] for r in y["frames"]),actual_contact_nonzero=sum(r["nonzero"] for r in y["frames"]),wave_pairs=sum(r==s for r,s in zip(x["waves"],y["waves"],strict=True)),raw_free_pairs=sum(r==s for r,s in zip(x["report"]["rows"],y["report"]["rows"],strict=True)),**y["stats"])
    s=dict(groups=groups,release_permitted=False);(d/"raw.json").write_text(json.dumps(rr,indent=2,allow_nan=False)+"\n");(d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
