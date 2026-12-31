"""M423 actual cross-corpus learned leaf edit at a native HMT3 input seam.
Baseline raw sensory cue and learned weights are fixed across probe arms;
the learned knowledge produces one bounded additive differential. This
is not end-to-end fixed-input dendritic memory or semantic generation.
Target token only enters offline evaluation / registered vocabulary fixture.
"""
from __future__ import annotations
import argparse,json,hashlib,random
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism import harmonic_native_probe as native
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.core import native_causal_resonance as h
from .benchmark_hmt2_held_morphology import candidate_pairs,allocation,SHA,verify as verify_file,VOCAB_SHA,MERGES_SHA,pin
from .benchmark_ordered_leaf_cross_corpus import EXT
from .source_bound_leaf_operator import LeafObservation,SourceBoundLeafOperator
from .ordered_leaf_operator import bind_predicted_leaves
from .leaf_native_intervention import propose,verify
from .benchmark_hmt3_native_transport import summaries
from .materialize_native_candidate import runtime_digest

def H(x):return hashlib.sha256(x.encode()).hexdigest()
def prepare(enc,seed,assets):
    rows={s:candidate_pairs(assets/f'ud-ewt/en_ewt-ud-{s}.conllu',enc,s)for s in SHA};groups,ids=allocation(rows,seed)
    known_lemma={l for rr in rows.values()for _,l,x,y in rr};known_id={i for rr in rows.values()for _,l,x,y in rr for i in (x,y)};ids=sorted(ids);lookup={x:i for i,x in enumerate(ids)}
    B=enc.compile_harmonic_microzones(ids).bins;L={x:tuple(enc.decompose_to_base_tokens(x))for x in ids};valid=lambda x:bool(x)and all(0<=i<enc.n_base for i in x)
    used_leaf=set();used_addr=set();obs=[]
    for name in ('held','cal','protected','fit'):
        for role,rr in groups[name].items():
            for _,lemma,x,y in rr:
                u,v=L[x],L[y];p,q=B[lookup[x]].tobytes(),B[lookup[y]].tobytes()
                if not valid(u)or not valid(v)or u==v or u in used_leaf or v in used_leaf or p==q or p in used_addr or q in used_addr:continue
                used_leaf.update((u,v));used_addr.update((p,q));
                if name!='held':obs.append(LeafObservation(H(f'{name}:{role}:{x}:{y}'),H(lemma),SHA['dev'if name=='cal'else'train'],role,name,u,v))
    owner=SourceBoundLeafOperator(obs);roles={r.role for r in obs};accepted=[]
    # Both external files observed only after owner is frozen.
    for source,sha in EXT.items():
        rows=candidate_pairs(assets/f'ud-{source}/en_{source}-ud-test.conllu',enc,'test',expected_sha=sha)
        candidates=[(role,l,x,y)for role,l,x,y in rows if role in roles and l not in known_lemma and x not in known_id and y not in known_id]
        eids=sorted({i for _,_,x,y in candidates for i in (x,y)});L={i:tuple(enc.decompose_to_base_tokens(i))for i in eids};table=enc.compile_harmonic_microzones(eids).bins;look={x:i for i,x in enumerate(eids)}
        uleaf=set(used_leaf);uaddr=set(used_addr);ulemma=set();uid=set()
        for role,l,x,y in sorted(candidates,key=lambda row:H(repr(row))):
            u,v=L[x],L[y];p,q=table[look[x]].tobytes(),table[look[y]].tobytes()
            if l in ulemma or x in uid or y in uid or not valid(u)or not valid(v)or u==v or p==q or u in uleaf or v in uleaf or p in uaddr or q in uaddr:continue
            ulemma.add(l);uid.update((x,y));uleaf.update((u,v));uaddr.update((p,q));receipt=owner.receipt(role,u,expected_owner=owner.owner,expected_generation=owner.generation(role))
            if receipt is not None:accepted.append((source,role,x,y,u,receipt,table[look[x]].copy(),table[look[y]].copy()))
    # one predeclared hash-selected probe per external corpus, before looking
    # at accuracy of the predicted address or native target score.
    chosen=[]
    for source in EXT:
        rr=[r for r in accepted if r[0]==source]
        if rr:chosen.append(min(rr,key=lambda v:H(f'{seed}:{v[0]}:{v[2]}')))
    return owner,obs,accepted,chosen

def run(seed,assets):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);rng=np.random.default_rng(seed)
    core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=True)
    try:
        enc=core.vsa_encoder;owner,obs,accepted,chosen=prepare(enc,seed,assets)
        if not chosen:return dict(seed=seed,eligible=0,cases=[],test_ticks=0,warm_ticks=0)
        # All registered decoder columns retained across arms. This is a fixed
        # 64-ID diagnostic vocabulary, not all GPT2 IDs and not trained speech.
        ids={i for _,_,x,y,*_ in chosen for i in (x,y)};ids.update(map(int,rng.choice(np.array(sorted(set(range(enc.vocab_size))-ids)),64-len(ids),replace=False)));ids=tuple(sorted(ids));core.spiking_language_loop.ensure_tokens(ids)
        assert len(core.spiking_language_loop.token_ids)==64;core.learning_enabled=False;core.life.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.spiking_language_loop.learning_enabled=False
        wp=pin(core.spiking_language_loop.w_projector);theta=(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates)
        cues={i:core.compute_stimulus_vec64([i]).detach().float().clone()for i in ids};warm=0
        for i in range(64):warm+=int(core._single_tick_cortical_step(cues[ids[i]],hippocampal_learning_override=False).zone_spikes.sum())
        rec=native.capture_receiver(core,h.a.HarmonicGeometry.fixed(),owner_id=f'm423-{seed}',module_to_zone=(0,1)*4);results=[];ticks=0;last=None
        for ix,row in enumerate(chosen):
            source,role,x,y,u,receipt,source_bins,target_bins=row;cue=cues[x]
            core._single_tick_cortical_step(cue,hippocampal_learning_override=False);ticks+=1;tick=int(core.chemistry.tick)
            cap=.05*float(torch.linalg.vector_norm(cue));p=propose(owner,receipt,u,enc,rec,source_tick=tick,max_native_norm=cap)
            if p is None:continue
            assert verify(p,owner,u,enc,rec,source_tick=tick);assert p.source_address_sha==hashlib.sha256(source_bins.tobytes()).hexdigest()
            act=p.action;norm=np.linalg.norm(act.native_delta);m,q=act.module,act.plane
            ortho=np.array([-act.harmonic_delta[1],act.harmonic_delta[0]]);d=rec.maps[m,q]@ortho;ortho*=norm/np.linalg.norm(d);d=rec.maps[m,q]@ortho
            controls={'orthogonal':replace(act,source_id=act.source_id+':orthogonal',harmonic_delta=ortho,native_delta=d)}
            # Wrong object from another qualified lexical source, same plane.
            wrong=next((v for v in accepted if v[2]!=x and v[5].output!=receipt.output),None)
            if wrong is not None:
                bins=bind_predicted_leaves(enc,(u,wrong[5].output));diff=rec.geometry.encode(bins)[1]-rec.geometry.encode(bins)[0];pair=diff[m,2*q:2*q+2];delta=rec.maps[m,q]@pair
                if np.linalg.norm(delta)>h.EPS:
                    pair=pair*norm/np.linalg.norm(delta);controls['wrong_object']=replace(act,source_id=act.source_id+':wrong-object',harmonic_delta=pair,native_delta=rec.maps[m,q]@pair)
            # The actual held target is only an offline oracle. Check whether
            # learned prediction equals its source address; never tune action
            # or choose a plane with this oracle.
            exact=p.predicted_address_sha==hashlib.sha256(target_bins.tobytes()).hexdigest();anchor=capture_native_checkpoint(core);metrics={};baseid=None
            for label,action in (('learned',act),*controls.items()):
                assert abs(float(np.linalg.norm(action.native_delta))-norm)<1e-12
                probe=native.run_probe(core,rec,action,cue,disposable=True,language_onset=True);assert capture_native_checkpoint(core)==anchor
                qpos=probe.base.vocabulary.index(y);rs=summaries(probe,action,y,rec);rs['rank']=[int(np.count_nonzero(arm.scores>arm.scores[qpos])+1)for arm in (probe.base,probe.plus,probe.minus)];assert rs['baseline_sham_exact']and rs['restored_all']
                if baseid is None:baseid=probe.base.identity
                else:assert baseid==probe.base.identity
                metrics[label]=rs;ticks+=4*rs['arm_ticks']
            results.append(dict(source=source,role=role,source_id=x,target_id=y,exact_predicted_addresses=exact,module=m,plane=q,probe_tick=tick,native_norm=float(norm),metrics=metrics));print('case',seed,source,exact,{k:(v['status'],v['rank'],v['odd'])for k,v in metrics.items()},flush=True);last=p,u,receipt
        stale=False
        if last:
            p,u,receipt=last;rule=receipt.rule;source=next(r for r in obs if r.role==receipt.role and r.split=='cal'and rule.apply(r.before)==r.after)
            owner.withdraw(source.source,expected_owner=owner.owner,expected_source_pin=source.pin,expected_generation=receipt.generation);stale=not verify(p,owner,u,enc,rec,source_tick=p.action.source_tick);assert stale
        assert wp==pin(core.spiking_language_loop.w_projector)and theta==(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates)
        return dict(seed=seed,eligible=len(accepted),cases=results,test_ticks=ticks,warm_ticks=64,warm_spikes=warm,registered_vocabulary=64,stale_rejected_before_physics=stale,weights_fixed=True)
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();assets=args.assets.resolve();verify_file(assets/'data/gpt2/vocab.json',VOCAB_SHA);verify_file(assets/'data/gpt2/merges.txt',MERGES_SHA);torch.set_num_threads(1);out=[]
    for seed in (423101,423111,423121):
        r=run(seed,assets);out.append(r);print('panel done',seed,len(r['cases']),flush=True);data=dict(complete=len(out)==3,scope='actual current unqualified HMT3 native Flat 2x128, cross-corpus observed role operators, fixed raw cue and weights, same-plane matched norm controls, no language training/deployment',runtime=list(runtime_digest(Path(__file__).resolve().parents[3])),panels=out);tmp=args.out.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n');tmp.replace(args.out)
