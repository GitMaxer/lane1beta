"""Actual synthetic BPE owner then physical Flat windows; no real corpus or G3."""
import json
from pathlib import Path
import tempfile
import torch

from test_night06_vsa_identity import real_flat, make_encoder, digest
from ziwago.organism.trainer_handoff import data_sha256


def run():
    torch.set_num_threads(2)
    rows=[]
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)
        e=make_encoder(path)
        # Repeated leaves, composed and unresolved IDs through actual native compiler.
        ids=[0,3,4,5,7,9,1,3,0]
        for tid in ids:
            bins=e._token_bins(tid);sdr=e.encode_token_id(tid)
            rows.append(dict(owner="vsa",tid=tid,bins=data_sha256(bins),sdr=data_sha256(sdr),
                             cort=data_sha256(e.project_token_to_cortex(tid)),state=digest(e)))
        rows.append(dict(owner="compiler",data=data_sha256(e.compile_cortical_table(ids)),
                         state=digest(e)))
        for plastic in (False,True):
            c=real_flat(path)
            loop=c.spiking_language_loop;loop.ensure_tokens(list(range(32)))
            for i,tokens in enumerate(([0],[3,4],[7,1],[5,3],[0,9],[2])):
                v=c.compute_stimulus_vec64(tokens)
                out=c.life.present(c,v,plastic_override=plastic,hippocampal_learning_override=False,
                                   route_lock_ids=[0,1])
                score=loop.predict(out,loop.token_ids)
                update=loop.learn(out,target_token=i,token_ids=loop.token_ids,task_modulation=.5,
                                 modulators={"ach":.5,"da":.4}) if plastic else None
                rows.append(dict(owner="actual_flat",plastic=plastic,position=i,
                    state=data_sha256(c.export_runtime_state()),raw=digest(out),
                    stimulus=data_sha256(v),score=data_sha256(score),
                    update=data_sha256(update),eventful=int(loop.last_spike_nonzero),
                    updated=update.get("updated") if isinstance(update,dict) else None,
                    ticks=[f.tick_id for f in out.zone_event_frames]))
    return rows

if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
