"""Actual detached exact-main three-patch native storage integration."""
import argparse,datetime,hashlib,json,tempfile,random
from pathlib import Path
import torch
import numpy as np
from test_v19_spiking_language import tiny_core
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_dht_tuple_intern import intern_native_dht_codes,_bank_digest
from ziwago.research.cam_checkpoint_stream import create_stream_delta,reconstruct_stream_delta

def normalize(s):
    c=s["core"]
    for row in c.get("language_memory_records",[]):
        stamp=row["observed_at"];assert datetime.datetime.fromisoformat(stamp).tzinfo is not None
        row["observed_at"]="wall-observation-time"
    cache=c.get("_apical_episode_cache")
    if cache is not None:
        for entry in cache["memory_stamp"]["items"]:
            f=entry["items"]
            if len(f)==2 and f[1] is None:continue
            assert len(f)==6 and isinstance(f[0],str) and all(type(f[k]) is int for k in (1,2,5))
            for k in (1,2,5):f[k]=0
    return data_sha256(s)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path);a=p.parse_args();assert not a.out.exists()
    random.seed(991);np.random.seed(991);torch.manual_seed(991)
    c=tiny_core()
    c._neuromod_reference=c._raw_neuromod_gains()
    c.spiking_language_loop.ensure_tokens(sorted(c._id_to_token_raw))
    modules=['spiking','dendritic','hippocampus']
    def pairs(phase):
        examples= [('What neurons integrate','basal dendrites'),('What sensory signals','neurons integrate'),('apical predictions','top-down signals'),('quux inhibit','basal signals')]
        if phase==2:examples=[('What dendrites','sensory signals'),('inhibit neurons','apical predictions')]
        return [TokenizedDialogPair('cam_main_compact_storage',c.encode_text(q),c.encode_text(t),2.5,split='train') for q,t in examples]
    start=int(c.chemistry.tick)
    c.train_wave_with_neuromodulator_reward(pairs(1),wave_idx=1,training_modules=modules)
    old=c.export_runtime_state();anchor=data_sha256(old);old_tick=int(c.chemistry.tick);h=c.life.hippo.episodic.vsa_dht
    assert len(h.episodes_vsa)>0
    base_stores=len(h.episodes_vsa)
    plain=c.train_wave_with_neuromodulator_reward(pairs(2),wave_idx=2,training_modules=modules)
    plain_tick=int(c.chemistry.tick);norm=normalize(c.export_runtime_state())
    c.load_runtime_state(old,remove_missing_attributes=True);assert data_sha256(c.export_runtime_state())==anchor
    h=c.life.hippo.episodic.vsa_dht;storage=intern_native_dht_codes(h,expected_sha256=_bank_digest(h),disposable=True)
    assert data_sha256(c.export_runtime_state())==anchor
    packed=c.train_wave_with_neuromodulator_reward(pairs(2),wave_idx=2,training_modules=modules)
    target=c.export_runtime_state();finger=data_sha256(target)
    assert normalize(c.export_runtime_state())==norm and int(c.chemistry.tick)==plain_tick
    for k in ("spiking_token_updates","response_tokens_trained","spiking_loss"):assert plain.get(k)==packed.get(k)
    with tempfile.TemporaryDirectory(prefix='cam_main_combined_storage_') as folder:
        d=Path(folder);b=d/'base.pt';t=d/'target.pt';delta=d/'stream.delta';out=d/'restored.pt'
        torch.save(old,b);torch.save(target,t);receipt=create_stream_delta(b,t,delta,adjacent_refs=True)
        reconstruct_stream_delta(b,delta,out,trusted_base_sha256=receipt['base_sha256'],trusted_target_sha256=receipt['target_sha256'],trusted_delta_sha256=receipt['archive_sha256'])
        assert hashlib.sha256(t.read_bytes()).digest()==hashlib.sha256(out.read_bytes()).digest()
        restore=torch.load(out,map_location='cpu',weights_only=True)
        assert data_sha256(restore)==finger
        c.load_runtime_state(restore,remove_missing_attributes=True);assert data_sha256(c.export_runtime_state())==finger
    r=dict(status='EXACT_MAIN_COMBINED_NATIVE_STORAGE',source_sha256=runtime_source_sha256(),actual_train_ticks=old_tick-start,subsequent_train_ticks=plain_tick-old_tick,
        base_stores=base_stores,final_stores=len(c.life.hippo.episodic.vsa_dht.episodes_vsa),storage=storage,matched_normalized_sha=norm,exact_stream=receipt,
        subsequent_training_same=True,exact_native_restored=True,G3_tested=False,release_permitted=False)
    with a.out.open('x') as out:json.dump(r,out,indent=2,allow_nan=False)
    print(json.dumps(r,indent=2))
if __name__=='__main__':main()
