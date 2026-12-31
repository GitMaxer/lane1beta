"""M418: actual Flat HMT3 transport probe, measured owner clock and chemistry.
Real GPT2 BPE source addresses and native post-temporal cues. Role rotation
is a deliberately artificial exact sparse shift (not language learned);
compare a matched in-plane orthogonal control at equal native norm. No
output labels enter rollouts, no weight updates/activation, no new gate.
"""
from __future__ import annotations
import argparse,json,random
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism import harmonic_native_probe as n
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.core import harmonic_microzones as h,adaptive_harmonic_morphogenesis as a,native_causal_resonance as c
from .benchmark_hmt_native_morphology import pin,verify,VOCAB_SHA,MERGES_SHA
from .materialize_native_candidate import runtime_digest

def summaries(probe,act,target,receiver):
    r=c.assess_probe(receiver,act,probe,target=target)
    frames=(probe.base.frames,probe.plus.frames,probe.minus.frames)
    def stack(arm,field):return np.stack([getattr(f,field)for f in arm])
    def mse(field,j):
        x,y=stack(frames[0],field),stack(frames[j],field);return float(np.mean((x-y)**2))
    x,y,z=probe.base.scores,probe.plus.scores,probe.minus.scores
    return dict(status=r.status,margins=r.margins,odd=r.odd,curvature=r.curvature,local_ticks=r.local_ticks,base_spikes=int(sum(f.zone_spikes.sum()for f in frames[0])),plus_spikes=int(sum(f.zone_spikes.sum()for f in frames[1])),minus_spikes=int(sum(f.zone_spikes.sum()for f in frames[2])),mesh_mse=[mse('activity',i)for i in (1,2)],zone_spike_mse=[mse('zone_spikes',i)for i in (1,2)],source_changed=[not np.array_equal(stack(frames[0],'final_source'),stack(frames[i],'final_source')) for i in (1,2)],score_odd_norm=float(np.linalg.norm((y-z)/2)),score_curvature_norm=float(np.linalg.norm((y+z)/2-x)),baseline_sham_exact=probe.base.identity==probe.sham.identity,restored_all=all(x.restored_sha==probe.anchor_sha for x in (probe.base,probe.sham,probe.plus,probe.minus)),arm_ticks=len(probe.base.frames),native_norm=float(np.linalg.norm(act.native_delta)),realized_norm=float(np.linalg.norm(probe.plus.cue.astype(np.float64)-probe.base.cue)),base_cue_norm=float(np.linalg.norm(probe.base.cue)))

def run(seed,assets):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);rng=np.random.default_rng(seed)
    core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=True)
    try:
        core.learning_enabled=False;core.life.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False
        owner=f'flat-{seed}';zones=(0,1)*4;g=a.HarmonicGeometry.fixed().replace(2,1,7);enc=core.vsa_encoder
        tv=core.encode_text('walk walking standing turn slowly observe move forward remain still remember stand upright running jumped quiet fast left right distance object color blue green red memory question action motion language shape');ids=tuple(dict.fromkeys(tv));assert len(ids)>=24
        core.spiking_language_loop.ensure_tokens(list(ids));vocab=tuple(core.spiking_language_loop.token_ids);assert len(vocab)==len(ids);core.spiking_language_loop.learning_enabled=False
        cues={i:core.compute_stimulus_vec64([i]).detach().float().clone() for i in ids};b=enc.compile_harmonic_microzones(ids).bins;addresses={i:b[j]for j,i in enumerate(ids)}
        state_pin=(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates)
        warm=0
        for i in range(64):warm+=int(core._single_tick_cortical_step(cues[ids[i%len(ids)]],hippocampal_learning_override=False).zone_spikes.sum())
        r=n.capture_receiver(core,g,owner_id=owner,module_to_zone=zones)
        # Artificial ring transform on independent actual source addresses;
        # neither held role nor true semantic transfer is asserted.
        fit_ids=ids[:6];held_ids=ids[6:12];use=ids[12:20];assert len(set(fit_ids+held_ids+use))==20
        s=rng.integers(1,256,8);shift_bins={i:h.shift_bins(addresses[i],s)for i in fit_ids+held_ids}
        def panel(name,sel):
            X=np.asarray([addresses[i]for i in sel]);Y=np.asarray([shift_bins[i]for i in sel]);return a.RolePairEvidence(owner,(int(core.chemistry.tick),)*len(sel),h.PairBatch(tuple(name+str(i)for i in sel),X,Y,np.ones((len(sel),8),bool)))
        law=a.qualify_role_transport(panel('fit-',fit_ids),panel('held-',held_ids));assert all(e.status=='qualified'for e in law.law.modules)
        chemistry=a.capture_native_chemistry(core.chemistry,zones,owner_id=owner);st=a.initial_resonance(g,chemistry,capacity=32)
        def advance(st,tid,modules=()):
            ch=a.capture_native_chemistry(core.chemistry,zones,owner_id=owner);assert (ch.tick,ch.time_ms)==(st.tick,st.time_ms)
            actual=core._single_tick_cortical_step(cues[tid],hippocampal_learning_override=False);assert core.chemistry.tick==ch.tick+1
            evt=a.ResonanceEvent(f'{owner}:token:{tid}:tick:{core.chemistry.tick}',int(core.chemistry.tick),float(core.chemistry.time_ms),np.full(8,a.ACTIVE),addresses[tid],owner)
            out,receipt=a.advance_resonance(st,evt,ch,law=law if modules else None,modules=modules)
            return out,receipt,int(actual.zone_spikes.sum()),ch
        results=[];ticks=0
        for case in range(4):
            # one actual source tick, then executed role transport on next
            # actual source observation; companion geometry is only a calibrated
            # artificial role, not a learned natural-language mapping.
            st,_,sp,ch=advance(st,use[2*case]);old=st;m=(case+seed)%8
            st,receipt,sp2,ch2=advance(st,use[2*case+1],(m,));ticks+=2
            cue=cues[use[2*case+1]];cap=.05*float(torch.linalg.vector_norm(cue));actions=c.transport_actions(r,old,st,receipt,max_native_norm=cap)
            if not actions:
                results.append(dict(case=case,module=m,transport=receipt.transport_status[m],native_ticks=2,source_spikes=sp+sp2,chemistry_availability=receipt.availability[m],probed=False));continue
            act=max(actions,key=lambda q:float(np.linalg.norm(q.native_delta)));assert act.module==m and act.source_tick==core.chemistry.tick
            # Orthogonal in same Fourier plane, adjusted by actual receiver so
            # native perturbation L2 dose matches exactly; no target tuning.
            q=np.array([-act.harmonic_delta[1],act.harmonic_delta[0]]);d=r.maps[m,act.plane]@q;q*=np.linalg.norm(act.native_delta)/np.linalg.norm(d);d=r.maps[m,act.plane]@q
            sham=replace(act,source_id=act.source_id+':orthogonal-control',harmonic_delta=q,native_delta=d)
            c.validate_action(r,sham);assert abs(np.linalg.norm(d)-np.linalg.norm(act.native_delta))<1e-12
            target=use[2*case+1];anchor=capture_native_checkpoint(core);probes={}
            for label,action in [('executed',act),('orthogonal',sham)]:
                probe=n.run_probe(core,r,action,cue,disposable=True,language_onset=True);assert capture_native_checkpoint(core)==anchor
                probes[label]=summaries(probe,action,target,r);ticks+=4*len(probe.base.frames)
            assert all(p['baseline_sham_exact'] and p['restored_all']for p in probes.values())
            results.append(dict(case=case,module=m,plane=act.plane,transport=receipt.transport_status[m],source_spikes=sp+sp2,probed=True,anchor=anchor.state['runtime_sha256'],target_id=target,delta_cos=float(np.dot(act.native_delta,d)/(np.linalg.norm(act.native_delta)*np.linalg.norm(d))),chemistry_availability=receipt.availability[m],metrics=probes))
        assert state_pin==(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates)
        return dict(seed=seed,registered_vocabulary=len(vocab),warm_ticks=64,warm_spikes=warm,physical_test_ticks=ticks,source_capture_state_unchanged=True,artificial_law_qualified=True,cases=results)
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();assets=args.assets.resolve();verify(assets/'data/gpt2/vocab.json',VOCAB_SHA);verify(assets/'data/gpt2/merges.txt',MERGES_SHA);torch.set_num_threads(1);out=[]
    for seed in (418101,418111,418121):
        r=run(seed,assets);out.append(r);print(seed,r,flush=True)
        data=dict(complete=len(out)==3,scope='actual unqualified shared HMT3 native source, three full small Flat, actual BPE and chemistry clock; artificial role shift; matched orthogonal control; real physical ticks, no semantic or production qualification',runtime=list(runtime_digest(Path(__file__).resolve().parents[3])),panels=out);tmp=args.out.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n');tmp.replace(args.out)
