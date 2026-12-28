"""Audit actual native feature bytes, frame transform, and replay update parity."""
import argparse,json,struct,zlib
from pathlib import Path
import numpy as np
import torch

from ziwago.research.cam_episode_frames import open_frame
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.cam_phase37_audit import reconstruct,counts


def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1
    reports=[]
    for r in rows:
        dense=r["arms"]["dense"];packed=r["arms"]["packed"]
        assert dense["replay"]==packed["replay"] and dense["normalized_after"]==packed["normalized_after"]
        assert dense["evaluated"]["results"]==packed["evaluated"]["results"]
        actual=reconstruct({**r,"arms":{"error":dense}})["error"]
        data=bytes.fromhex(r["encoded_frame_hex"]);b=open_frame(data)
        p=r["pack"]
        assert len(data)==p["candidate_frame_sizes"][p["codec"]]==min(p["candidate_frame_sizes"].values())
        assert b["mode"]==p["codec"]
        n,d=b["shape"];assert p["feature_bytes"]==n*d*4 and n==p["records"]==p["released_feature_tensors"]
        x=np.array([v["feature"] for v in r["historical_bank"]],dtype="<f4")
        assert x.shape==(n,d)
        payload=b["features"]
        # Independent transposition/inverse implemented using scalar byte
        # slices; do not call original replay codec.
        if b["mode"]=="raw":recovered=payload
        else:
            plane=n*d;out=bytearray(n*d*4)
            for k in range(4):out[k::4]=payload[k*plane:(k+1)*plane]
            if b["mode"]=="xor-byte-plane":
                row=d*4
                for i in range(row,len(out)):out[i]^=out[i-row]
            recovered=bytes(out)
        assert recovered==x.tobytes()
        assert b["metadata"]==[{k:v for k,v in row.items() if k!="feature"} for row in r["historical_bank"]]
        bank=[dict(m,feature=torch.tensor(v,dtype=torch.float32)) for m,v in zip(b["metadata"],x,strict=True)]
        assert data_sha256(bank)==p["logical_sha256"]==r["bank_sha256"]
        encoded=dict(format="cam.event-replay-block.v1",logical_sha256=r["bank_sha256"],frame=data)
        assert data_sha256(encoded)==p["packed_sha256"]
        assert p["packed_accounted_bytes"]<p["dense_accounted_bytes"] and p["protected_exact"] and r["corruption_rejected"]==2
        reports.append(dict(seed=r["seed"],records=n,features_bytes=n*d*4,codec=p["codec"],candidate_frame_sizes=p["candidate_frame_sizes"],
            dense_accounted_bytes=p["dense_accounted_bytes"],packed_accounted_bytes=p["packed_accounted_bytes"],released=n,
            checkpoint_bytes=r["checkpoint_bytes"],pack_seconds=r["pack_seconds"],native_replay=actual,
            live=counts(dense["evaluated"]),logical_checkpoint_and_live_exact=True))
    return dict(status="AUDITED_NATIVE_EXACT_EVENT_BLOCK",source_sha256=rows[0]["source_sha256"],samples=reports,
                G3_tested=False,release_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    result=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
