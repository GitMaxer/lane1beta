"""Actual malformed sensory receipts at prior and candidate entrypoints."""
import json
from pathlib import Path
import tempfile
import warnings

import torch

from test_night06_vsa_identity import real_flat,make_encoder,digest
from ziwago.core.sdr import HashedCorticalSDREncoder
from ziwago.organism.trainer_handoff import data_sha256


def run():
    torch.set_num_threads(2)
    result=[]
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)
        e=make_encoder(path)
        exact=e.encode_token_id(3)
        e.bpe_children[3]=(-1,1)
        pre=digest(e)
        try:
            leaves=e.decompose_to_base_tokens(3);code=e.encode_token_id(3)
            row=dict(case="negative_BPE_child",admitted=True,leaves=leaves,
                     same_sdr_as_real_AB=torch.equal(code,exact))
        except ValueError as exc:
            row=dict(case="negative_BPE_child",admitted=False,error=str(exc))
        row["owner_unchanged"]=digest(e)==pre;result.append(row)
        e=HashedCorticalSDREncoder(seed=21);pre=digest(e)
        try:
            out=e.encode_tokens(torch.tensor([False,True]),learn=True)
            row=dict(case="boolean_hashed_IDs",admitted=True,active=out.sum(1).tolist(),
                     learned_updates=e.learn_updates)
        except ValueError as exc:
            row=dict(case="boolean_hashed_IDs",admitted=False,error=str(exc))
        row["owner_changed"]=digest(e)!=pre;result.append(row)
        for tag in ("imaginary","narrowing_overflow"):
            e=HashedCorticalSDREncoder(seed=21);pre=digest(e)
            w=(e.micro_weights.to(torch.complex64)+.5j if tag=="imaginary"
               else torch.full_like(e.micro_weights,1e100,dtype=torch.float64))
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    e.load_state_dict({"micro_weights":w,"learn_updates":1})
                row=dict(case=tag,admitted=True,materialized_finite=bool(e.micro_weights.isfinite().all()))
            except ValueError as exc:
                row=dict(case=tag,admitted=False,error=str(exc))
            row["owner_changed"]=digest(e)!=pre;result.append(row)
        c=real_flat(path);c.get_vec64(0);pre=data_sha256(c.export_runtime_state())
        expected=c.vsa_encoder.project_token_to_cortex(0)
        try:
            q=c.get_vec64(.9)
            row=dict(case="float_cache_alias",admitted=True,same_as_real_token0=torch.equal(q,expected))
        except ValueError as exc:row=dict(case="float_cache_alias",admitted=False,error=str(exc))
        row["owner_unchanged"]=data_sha256(c.export_runtime_state())==pre;result.append(row)
        c=real_flat(path);v1=c.get_vec64(3);expected=v1.clone()
        pre=data_sha256(c.export_runtime_state())
        v1.fill_(99.)
        changed=data_sha256(c.export_runtime_state())!=pre
        actual=c.get_vec64(3);raw_l2=float((actual-expected).norm())
        c.life.training_active=False
        frame=c.life.tick(c,actual,route_lock_ids=[0,1]).zone_event_frames[0]
        result.append(dict(case="returned_cache_vector_mutation",owner_changed=changed,
                           subsequent_input_delta_l2=raw_l2,physical_tick=frame.tick_id,
                           physical_receipt_sha=digest(frame),
                           actual_router_input_l2=float(frame.router_input.norm())))
    return result

if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
