"""Zero physical tick diagnostic of stock pooling and temporal transport.

Constructive moment cache retains strictly more data than a 64D summary. It
is not an equal-information challenger or evidence of role learning. Original
Stage 6 groups, original BPE and fixed normal codec; no native writer.
"""
from __future__ import annotations

import argparse
import json
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import random
import numpy as np

from .contextual import sequence_views, TRANSITIONS, _unit
from .native_composition_probe import ADJ, COUNTS, POOLS
from .native_probe import ASSETS

STOP = frozenset("the a an to of in on is are was were and or for with that this it do can you what how why where when who tell me about".split())
STRIP = " .,!?;:'()[]{}" + chr(34)


def moments(vectors, mask):
    """Base, content, and local position-weighted content moments + counts."""
    v = np.asarray(vectors, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    if v.ndim != 2 or v.shape[1] != 64 or not len(v) or m.shape != (len(v),) or not np.isfinite(v).all():
        raise ValueError("explicit token rows and content mask required")
    pos = np.arange(len(v), dtype=np.float64)
    base = np.where(m, 3.5, .25)
    return (len(v), (v*base[:,None]).sum(0), v[m].sum(0), (v* (m*pos)[:,None]).sum(0),
            float(base.sum()), float(m.sum()), float((m*pos).sum()))


def join_moments(l, r):
    nl, al, bl, cl, a, b, c = l
    nr, ar, br, cr, d, e, f = r
    coef = .525 / (nl+nr)
    numerator = al + ar + coef*(cl+cr+nl*br)
    denominator = a+d+coef*(c+f+nl*e)
    # Match the stock normalization floor for zero; authored panel is nonzero.
    raw = numerator/max(1e-5,denominator)
    return raw/max(1e-12,float(np.linalg.norm(raw)))


def transition_moments(vectors):
    x=np.stack([_unit(v) for v in np.asarray(vectors,dtype=np.float64)])
    if x.shape[1]!=64 or len(x)<2:
        raise ValueError("transition requires at least two 64D rows")
    return (np.sum(np.roll(x[:-1],1,axis=1)*x[1:],axis=0),x[0],x[-1])


def join_transition(l,r):
    return _unit(l[0]+np.roll(l[2],1)*r[1]+r[0])


def inspect_panel(core,torch):
    clock=lambda:(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    before=clock()
    if core.temporal_mode!="normal": raise RuntimeError("normal stock codec required")
    codec=core.temporal_codec
    if (codec.d_vec,codec.n_gamma_slots,codec.bins_per_gamma,codec.value_scale)!=(64,1,81,.5):
        raise RuntimeError("pinned stock codec mismatch")
    name=codec.ROLE_SLOT_NAMES[0]
    def observe(analog):
        analog=np.asarray(analog,dtype=np.float32)
        tensor=torch.as_tensor(analog)
        events,_=codec.encode_roles_into_theta_spike_train({name:tensor})
        if events.shape!=(81,64) or not bool((events.sum(0)==1).all()):
            raise RuntimeError("normal single-slot transport must emit one event per coordinate")
        delay=events.argmax(0).numpy().copy()
        decoded=core._transmit_temporal_vector(tensor).detach().cpu().numpy().copy()
        return delay,decoded
    cache={}
    def source(text):
        # Explicit source IDs and direct stock bypass analog, same disposable core.
        ids=core.encode_text(text)
        words=[core.decode_token(t).strip(STRIP).lower() for t in ids]
        mask=np.asarray([len(w)>=4 and w not in STOP for w in words],dtype=bool)
        rows=np.stack([core.get_vec64(t).detach().float().cpu().numpy() for t in ids])
        try:
            core.temporal_mode="bypass"
            analog=core.compute_stimulus_vec64(ids).detach().float().cpu().numpy().copy()
        finally:
            core.temporal_mode="normal"
        native=core.compute_stimulus_vec64(ids).detach().float().cpu().numpy().copy()
        delays,decoded=observe(analog)
        if not np.array_equal(native,decoded):raise RuntimeError("direct normal codec not bit-exact")
        return ids,rows,analog,native,delays,moments(rows,mask),transition_moments(rows)
    summaries={};pin=sha256()
    for tag,pool,n in zip(("fit","select","cal","held"),POOLS,COUNTS):
        stats=dict(groups=n,pairs=0,token_concat=0,moment_delay_exact=0,changed_delays=0,
                   direct_source_collisions=0,post_codec_source_collisions=0,codec_new_collisions=0,
                   pairwise_outcome_comparisons=0,clipped_join_cases=0,clipped_join_components=0,
                   max_analog_l2=0.,max_moment_post_l2=0.,max_codec_l2=0.,max_transition_l2=0.,
                   max_bound_excess=0.,max_role_view_l2_from_independent=0.)
        for i in range(n):
            adj=ADJ[i//len(pool)];noun=pool[i%len(pool)];other=pool[(i+5)%len(pool)]
            left=(f"The {adj} {noun} is warm.",f"The {adj} {noun} is cold.")
            right=(f"The {adj} {other} is moving.",f"The {adj} {other} is still.")
            ls=[source(t) for t in left];rs=[source(t) for t in right];outs=[]
            for k,l in enumerate(ls):
                for j,r in enumerate(rs):
                    q=source(left[k]+" "+right[j]);outs.append(q);stats["pairs"]+=1
                    if q[0]!=l[0]+r[0]:raise RuntimeError("pinned Stage 6 token concatenation changed")
                    stats["token_concat"]+=1
                    moment=join_moments(l[5],r[5]);md,mp=observe(moment)
                    av=float(np.linalg.norm(q[2].astype(float)-moment))
                    pv=float(np.linalg.norm(q[3].astype(float)-mp))
                    dv=float(np.linalg.norm(q[2].astype(float)-q[3]))
                    stats["max_analog_l2"]=max(stats["max_analog_l2"],av)
                    if av>3e-6:raise RuntimeError("moment control failed stock analog tolerance")
                    stats["max_moment_post_l2"]=max(stats["max_moment_post_l2"],pv)
                    stats["max_codec_l2"]=max(stats["max_codec_l2"],dv)
                    changes=int(np.count_nonzero(q[4]!=md));stats["changed_delays"]+=changes
                    stats["moment_delay_exact"]+=int(changes==0)
                    clip=np.maximum(np.abs(q[2].astype(float))-.5,0.)
                    stats["clipped_join_cases"]+=int(np.any(clip))
                    stats["clipped_join_components"]+=int(np.count_nonzero(clip))
                    raw_bound=.05+float(np.linalg.norm(clip))
                    if raw_bound<1:
                        # Re-normalization geometric bound for unit analog; FP slack explicit.
                        bound=np.sqrt(2.-2.*np.sqrt(1.-raw_bound**2))
                        stats["max_bound_excess"]=max(stats["max_bound_excess"],dv-bound)
                        if dv>bound+3e-6:raise RuntimeError("codec exceeded quantization/clipping bound")
                    vv=sequence_views(q[3],q[1]);tv=join_transition(l[6],r[6]);td=float(np.linalg.norm(tv-vv[TRANSITIONS]))
                    stats["max_transition_l2"]=max(stats["max_transition_l2"],td)
                    if td>3e-12:raise RuntimeError("directed transition control mismatch")
                    lr=sequence_views(l[3],l[1])["relative_role64"]
                    rr=sequence_views(r[3],r[1])["relative_role64"]
                    role_error=float(np.linalg.norm(_unit(lr+rr)-vv["relative_role64"]))
                    stats["max_role_view_l2_from_independent"]=max(stats["max_role_view_l2_from_independent"],role_error)
                    pin.update(np.asarray(q[0],dtype="<i8").tobytes());pin.update(q[2].astype("<f4").tobytes());pin.update(q[4].astype("<i8").tobytes())
            for a,b in combinations(outs,2):
                stats["pairwise_outcome_comparisons"]+=1
                same_a=np.array_equal(a[2],b[2]);same_d=np.array_equal(a[4],b[4])
                stats["direct_source_collisions"]+=int(same_a)
                stats["post_codec_source_collisions"]+=int(same_d)
                stats["codec_new_collisions"]+=int(same_d and not same_a)
        summaries[tag]=stats
    after=clock()
    if before!=after:raise RuntimeError("input-only control advanced physical clocks")
    return dict(clocks_before=before,clocks_after=after,partitions=summaries,receipt=pin.hexdigest())


def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--source-commit",required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[8311,8317]);a=p.parse_args()
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    for name,digest in ASSETS.items():
        if sha256((a.assets/"data/gpt2"/name).read_bytes()).hexdigest()!=digest:raise RuntimeError("BPE asset mismatch")
    torch.set_num_threads(1)
    output={"scope":"Stage6 constructive pooled/transport control only, no equal-information or native learning claim","source_commit":a.source_commit,"assets":ASSETS,"seeds":{}}
    for seed in a.seeds:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:r=inspect_panel(core,torch)
        finally:core.close()
        output["seeds"][str(seed)]=r
        print(seed,r,flush=True)
        a.out.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":main()
