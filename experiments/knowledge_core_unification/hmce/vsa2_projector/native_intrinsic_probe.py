"""Actual Flat input, apical SWR readout and paired reversible native tick probe.

Disposable small Flat, authored four-class supervision, no master checkpoint,
no native atlas/HKB write, no claim of language generation. Readout training
writes only this disposable instance, via its native documented local replay.
"""
from __future__ import annotations
import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from .native_probe import ASSETS,corpus
from .native_morph_probe import _feature
from .intrinsic import Evidence,train,evaluate,_counts,_select,upper_binomial
from .role_discovery import Transition,discover
from .resonant_binding import fwht
from .semantic_atlas import _sha

def split(rows,arm):
    result=[[],[],[],[]]
    pairsets=[[],[],[],[]]
    for part in ("fit","cal","test"):
        grouped={}
        for row in rows[part]:grouped.setdefault(row.group,[]).append(row)
        names=sorted(grouped)
        for group,items in grouped.items():
            label=next(iter(items[0].annotations))
            # Disjoint calibration by scenario group; alternate sorted nouns
            # within every authored category, not by observed outcome.
            same=[g for g in names if g.split("/")[1]==label]
            idx=0 if part=="fit" else 3 if part=="test" else 1+same.index(group)%2
            converted=[]
            for row in items:
                ann=next(iter(row.annotations.values()))
                e=Evidence(group,row.identity,label if ann.occupancy==(0.,0.,1.) else None,_feature(row.views,arm))
                result[idx].append(e);converted.append(e)
            # Authored affirmative vs denied direction; clustering never
            # consumes the semantic label. No claim unrestricted discovery.
            # Separate role panel reserves 4 of 12 fit nouns per category
            # for selection; all calibration groups stay available (16
            # independent two-group contrast units, not an impossible gate).
            ri=(int(same.index(group)>=8) if part=="fit" else 2 if part=="cal" else 3)
            pairsets[ri].append(Transition(converted[1],converted[0]))
    return tuple(result),tuple(pairsets)

def _receipt(ro):
    h=sha256()
    # Readout dependency tensors plus its actively allocated matrix/column map.
    names=("w_apical_branch","w_swr_dend_out","w_dend_out","w_core_dend_out","w_basal_branch")
    for name in names:
        a=getattr(ro,name).detach().cpu().contiguous().numpy()
        h.update(name.encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    h.update(json.dumps(ro.col_to_tok).encode());return h.hexdigest()

def native_readout(core,parts,torch,seed):
    fit,select,cal,held=parts;ro=core.dendritic_plateau_readout
    labels=sorted({e.label for e in fit if e.label is not None})
    ids=[core.encode_text(" "+s) for s in labels]
    if any(len(x)!=1 for x in ids) or len({x[0] for x in ids})!=len(labels):
        raise RuntimeError("single-token supervised labels required")
    ids=[x[0] for x in ids]
    for t in ids:ro._ensure_token_col(t)
    def cue(x):
        return torch.as_tensor(np.asarray(x),dtype=torch.float32)
    pos=[e for e in fit if e.label is not None]
    before=_receipt(ro);updates=0
    for epoch in range(4):
        order=np.random.default_rng(seed+epoch).permutation(len(pos))
        stats=ro.imprint_apical_replay([cue(pos[i].point) for i in order],
                                     [ids[labels.index(pos[i].label)] for i in order])
        updates+=stats["apical_replay_updates"]
    trained=_receipt(ro)
    if updates==0 or trained==before:raise RuntimeError("native replay did not update")
    def score(p):
        with torch.no_grad():
            code=ro.apical_episode_code(cue(p))
            logits=ro.apical_logits(code,gate=1.)
        if logits is None or logits.numel()!=len(labels) or not torch.isfinite(logits).all():
            raise RuntimeError("native apical scores")
        a=logits.detach().double().cpu().numpy();o=np.argsort(-a,kind="stable")
        return a,code.detach().cpu().numpy(),(labels[o[0]],float(-a[o[0]]),float(a[o[0]]-a[o[1]]))
    sel=[score(e.point)[2] for e in select];cut,gap,selection=_select(select,sel)
    calibration=_counts(cal,[score(e.point)[2] for e in cal],cut,gap)
    qualified=calibration["accepted_groups"]>=12 and calibration["upper95"]<=.25
    hs=[score(e.point)[2] for e in held]
    raw=_counts(held,hs,cut,gap)
    final=raw if qualified else _counts(held,hs,-1e30,1e30)
    known=[e for e in held if e.label is not None]
    raw_correct=sum(score(e.point)[2][0]==e.label for e in known)
    # Controlled direct raw observed cue -> two-slot distributed codec -> actual
    # native APICAL readout. Not an acquired atlas address nor HKB integration.
    # Foil selected from different authored category solely for intervention.
    interventions={};physical_inputs=None
    for width in (256,512):
        counts=dict(n=len(known),direct_correct=0,recovered_correct=0,swapped_correct=0,zero_correct=0,
                    winner_parity=0,changed_swap=0,positive_margin_delta=0,max_logit_error=0.,max_code_error=0.,
                    max_reconstruction_error=0.,margin_delta_sum=0.)
        for index,e in enumerate(known):
            f=next(x for x in known[index+1:]+known[:index+1] if x.label!=e.label)
            rng=np.random.default_rng(int(e.source[:16],16))
            perm=rng.permutation(64);sign=rng.integers(0,2,64)*2-1
            v=np.zeros(width);v[:64]=np.asarray(e.point)[perm]*sign
            v[64:128]=np.asarray(f.point)[perm]*sign
            decoded=fwht(fwht(v));direct=np.asarray(e.point)
            restored=np.empty(64);restored[perm]=decoded[:64]*sign
            swapped=np.empty(64);swapped[perm]=decoded[64:128]*sign
            l0,c0,s0=score(direct);l1,c1,s1=score(restored);l2,_,s2=score(swapped);l3,_,s3=score(np.zeros(64))
            target=labels.index(e.label)
            def margin(l):return l[target]-max(l[j] for j in range(len(l)) if j!=target)
            d=float(margin(l1)-margin(l2))
            counts["direct_correct"]+=s0[0]==e.label
            counts["recovered_correct"]+=s1[0]==e.label
            counts["swapped_correct"]+=s2[0]==e.label
            # Zero output tied is abstention, never a successful top1.
            counts["zero_correct"]+=s3[0]==e.label and s3[2]>0
            counts["winner_parity"]+=s0[0]==s1[0]
            counts["changed_swap"]+=float(np.max(np.abs(l1-l2)))>1e-6
            counts["positive_margin_delta"]+=d>0
            counts["margin_delta_sum"]+=d
            counts["max_logit_error"]=max(counts["max_logit_error"],float(np.max(np.abs(l1-l0))))
            counts["max_code_error"]=max(counts["max_code_error"],float(np.max(np.abs(c1-c0))))
            counts["max_reconstruction_error"]=max(counts["max_reconstruction_error"],float(np.max(np.abs(restored-direct))))
            if index==0 and width==256:
                # Downstream actual native score->cue mapping, not invented logits.
                physical_inputs=[core._language_score_context(ids,torch.tensor(l,dtype=torch.float32),cue(direct))
                                 for l in (l0,l1,l2,l3)]
        counts["mean_target_margin_delta"]=counts.pop("margin_delta_sum")/len(known)
        interventions[str(width)]=counts
    if _receipt(ro)!=trained:raise RuntimeError("native readout mutated during evaluation")
    return dict(train_updates=updates,weights_before=before,weights_after=trained,weights_fixed_during_reads=True,
                labels=labels,token_ids=ids,fit_n=len(pos),select=selection,calibration=calibration,
                qualified=qualified,held=final,held_without_calibration_gate=raw,forced_known_correct=raw_correct,
                known_n=len(known),interventions=interventions),physical_inputs

def physical_probe(core,inputs,torch):
    """Fixed-state one native tick per arm; evaluation transaction restores state."""
    before=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    stamp=_receipt(core.dendritic_plateau_readout);results=[];signals=[]
    for name,x in zip(("direct","roundtrip","swapped","zero"),inputs):
        with core.evaluation_context(strict_content=True):
            inside0=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
            out=core._single_tick_cortical_step(x,hippocampal_learning_override=False)
            inside1=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
            if tuple(b-a for a,b in zip(inside0,inside1))!=(1,1):
                raise RuntimeError("actual complete tick missing")
            spikes=out.zone_spikes.detach().float().cpu().numpy().copy()
            drive=out.combined_l5_drive.detach().float().cpu().numpy().copy()
            signals.append((spikes,drive))
            results.append(dict(arm=name,inside_clocks=[inside0,inside1],zone_spikes_nonzero=int(np.count_nonzero(spikes)),
                                l5_norm=float(np.linalg.norm(drive)),input_norm=float(x.norm())))
        after=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
        if after!=before or _receipt(core.dendritic_plateau_readout)!=stamp:
            raise RuntimeError("paired physical evaluation rollback failed")
    return dict(arms=results,clocks_restored=True,readout_weights_restored=True,
                roundtrip_spike_max_delta=float(np.max(np.abs(signals[0][0]-signals[1][0]))),
                roundtrip_l5_max_delta=float(np.max(np.abs(signals[0][1]-signals[1][1]))),
                swap_spike_max_delta=float(np.max(np.abs(signals[0][0]-signals[2][0]))),
                swap_l5_max_delta=float(np.max(np.abs(signals[0][1]-signals[2][1]))),
                scope="native score-derived cue intervention, one complete tick in evaluation transaction; not output decoding")

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[8311,8317]);a=p.parse_args()
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    for n,h in ASSETS.items():
        if sha256((a.assets/"data/gpt2"/n).read_bytes()).hexdigest()!=h:raise RuntimeError("BPE SHA mismatch")
    torch.set_num_threads(1)
    output={"scope":"actual disposable Flat source/actual native apical local replay and paired readout; authored challenge, no HKB/native atlas write","seeds":{}}
    for seed in a.seeds:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            rows,shuffled,_,receipt=corpus(core);arms={}
            for arm,data in (("stock64",rows),("ordered64",rows),("scrambled64",shuffled)):
                parts,pairs=split(data,arm);profile,fit=train(*parts[:3]);held=evaluate(profile,*parts)
                # Input challenge may have zero transitions, so explicitly
                # report unavailable role geometry rather than silently dropping.
                try:role=discover(*pairs)
                except ValueError as ex:role={"status":"unavailable","reason":str(ex)}
                arms[arm]={"fit":fit,"held":held,"roles":role}
                print(seed,arm,"rank",fit["rank"],"qualified",fit["qualified"],"held",held["actual"],
                      "raw",held["controls"],"roles",role.get("qualified"),flush=True)
            parts,_=split(rows,"stock64")
            native,inputs=native_readout(core,parts,torch,seed)
            print(seed,"native readout",native,flush=True)
            # Execute only a single fixed seed's four physical transactions.
            physical=physical_probe(core,inputs,torch) if seed==a.seeds[0] else {"status":"not scheduled; bounded 4 ticks total"}
            print(seed,"physical",physical,flush=True)
            output["seeds"][str(seed)]={"input_receipt":receipt,"geometry":arms,"native":native,"physical":physical}
        finally:core.close()
        # Save each completed seed; a later error never masquerades as full qualification.
        a.out.write_text(json.dumps(output,indent=2,allow_nan=False))
if __name__=="__main__":main()
