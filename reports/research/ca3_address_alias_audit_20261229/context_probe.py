"""Actual stock Flat prompt composition, then isolated native CA3 component.
Controlled prefix-length stress, no physical ticks, no model training.
"""
from __future__ import annotations
import argparse, hashlib,json,subprocess,time
from pathlib import Path
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from probe import PIN, ASSET_HASH, FIXED, SEED, raw_hash, sha_bytes

LENS=(0,1,2,4,8,16)
PREFIX=' tree river mountain garden window forest table castle cloud road mountain stone paper forest garden ocean'

@torch.no_grad()
def trial(core,ids1,ids2):
    q=[core.compute_stimulus_vec64(ids) for ids in (ids1,ids2)]
    assert all(v.shape==(64,) and bool(torch.isfinite(v).all()) and float(v.norm())>0 for v in q)
    q=[torch.nn.functional.normalize(v,p=2,dim=0) for v in q]
    h=[ReadoutMath.compute_cortical_sdr2048(ids,normalize=False) for ids in (ids1,ids2)]
    ro=DendriticPlateauMatrixReadout(d_vec=64,d_dend=8192,seed=SEED+1405)
    written=[]; traces=[]
    for ids,v,y in zip((ids1,ids2),q,(4077,7872)):
        idx=ReadoutBanks._imprint_ca3_pole(ro,v,ids,[y],1.5)
        status=ro.register_episode_trace(idx,[y,50256]);written.append(int(idx));traces.append(str(status))
    retrieval=[]
    for v,s in zip(q,h):
        chosen,poles=ReadoutMath.clean_up_stimulus_in_ca3_attractor(ro,v,q_sdr2048=s)
        retrieval.append({'selected':int(ro.last_top_pole_idx),'best_score':float(ro.last_top_pole_resonance),'chosen_sha256':raw_hash(chosen),'ranked_scores':[float(p[0]) for p in poles]})
    return {'prompt_ids':[ids1,ids2],'q_sha256':[raw_hash(v) for v in q], 'q_bytes_equal':raw_hash(q[0])==raw_hash(q[1]),'q_cosine':float(torch.dot(*q)),'q_l2':float((q[0]-q[1]).norm()),
        'sdr_sha256':[raw_hash(v) for v in h],'sdr_equal':torch.equal(*h),'sdr_active':[int(v.count_nonzero()) for v in h], 'sdr_jaccard':float((h[0].bool()&h[1].bool()).sum())/int((h[0].bool()|h[1].bool()).sum()),
        'written_poles':written,'trace_status':traces,'retrieved':retrieval,'distinct_written_poles':written[0]!=written[1],'distinct_retrieved_poles':retrieval[0]['selected']!=retrieval[1]['selected'],
        'both_resolve_own_written_pole':all(p['selected']==j for p,j in zip(retrieval,written)), 'trace_final':[ro.episode_trace_status(j) for j in sorted(set(written))], 'response_ids':[4077,7872]}

def run(a):
    assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
    assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
    hashes={n:sha_bytes((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSET_HASH};assert hashes==ASSET_HASH
    torch.set_num_threads(1);torch.set_num_interop_threads(1); t0=time.monotonic()
    core=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    prefix=core.clause_content_ids(core.encode_text(PREFIX)); assert len(prefix)>=16;prefix=prefix[:16]; assert len(prefix)==16
    forbidden={i for a,b in FIXED for i in (a,b,(b+1)%50257)}; assert not forbidden.intersection(prefix)
    t=int(core.chemistry.tick); tick=int(core.moe_cortex.global_clock_tick);steps=int(core.moe_cortex.synaptic_mesh.total_steps)
    assert (t,tick,steps)==(0,0,0)
    results=[]
    print('native prefix',prefix,'mode',core.temporal_mode,flush=True)
    for scope,pairs in [('alias',FIXED),('shifted_nonalias',tuple((a,(b+1)%50257) for a,b in FIXED))]:
        for x,y in pairs:
            for k in LENS:
                i=prefix[:k]+[x];j=prefix[:k]+[y];r=trial(core,i,j)
                results.append({'scope':scope,'ids':[x,y],'prefix_len':k,**r})
        print(scope,'done',time.monotonic()-t0,flush=True)
    assert int(core.chemistry.tick)==t and int(core.moe_cortex.global_clock_tick)==tick and int(core.moe_cortex.synaptic_mesh.total_steps)==steps
    result={'tested_source':PIN,'runtime_source_sha256':runtime_source_sha256(),'assets_sha256':hashes,'seed':SEED,'prefix_text':PREFIX,'prefix_ids':prefix,
            'prefix_lengths':LENS,'temporal_mode':core.temporal_mode,'actual_physical_ticks':0,'full_flat_learning':False,'scope':'actual native query composition + separate isolated controlled CA3 writer/cleanup, not whole-owner native learning or behavior',
            'results':results,'elapsed_seconds':time.monotonic()-t0}
    with a.out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print('finished',result['elapsed_seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
