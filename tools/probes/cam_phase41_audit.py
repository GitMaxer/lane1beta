"""Audit exact native checkpoint byte storage and matched actual replay."""
import argparse,json
from pathlib import Path
import torch

from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.cam_phase40_audit import audit as previous_audit


def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1
    # Reuse the independent scalar inverse and native SGD audit for the
    # original bytes carrier, then check the new storage graph separately.
    previous=[]
    for r in rows:
        p=r["packs"]["bytes"]
        previous.append(dict(**{k:v for k,v in r.items() if k not in ("packs","arms","checkpoint_bytes")},
            pack=p,arms={"dense":r["arms"]["dense"],"packed":r["arms"]["bytes"]},
            checkpoint_bytes={"dense":r["checkpoint_bytes"]["dense"],"packed":r["checkpoint_bytes"]["bytes"]},
            pack_seconds=p["pack_seconds"],encoded_frame_hex=p["encoded_frame_hex"],corruption_rejected=p["corruption_rejected"]))
    base=previous_audit(previous)
    reports=[]
    for r,b in zip(rows,base["samples"],strict=True):
        p=r["packs"]["uint8"];old=r["packs"]["bytes"]
        assert p["encoded_frame_hex"]==old["encoded_frame_hex"]
        data=bytes.fromhex(p["encoded_frame_hex"])
        tensor=torch.tensor(list(data),dtype=torch.uint8)
        encoded=dict(format="cam.event-replay-block.uint8.v1",logical_sha256=r["bank_sha256"],frame=tensor)
        assert data_sha256(encoded)==p["packed_sha256"]
        assert p["records"]==p["released_feature_tensors"]==old["records"] and p["logical_sha256"]==old["logical_sha256"]
        assert p["packed_accounted_bytes"]<p["dense_accounted_bytes"] and p["protected_exact"] and p["corruption_rejected"]==2
        a=r["arms"]
        assert a["uint8"]["replay"]==a["dense"]["replay"] and a["uint8"]["normalized_after"]==a["dense"]["normalized_after"]
        assert a["uint8"]["evaluated"]["results"]==a["dense"]["evaluated"]["results"]
        z=r["zip_layout"];assert not z["bytes"]["exact_frame_storage_members"] and z["uint8"]["exact_frame_storage_members"]
        reports.append(dict(seed=r["seed"],records=p["records"],frame_bytes=len(data),dense_accounted_bytes=p["dense_accounted_bytes"],
            bytes_accounted_bytes=old["packed_accounted_bytes"],uint8_accounted_bytes=p["packed_accounted_bytes"],
            checkpoint_bytes=r["checkpoint_bytes"],zip_layout=z,pack_seconds={k:v["pack_seconds"] for k,v in r["packs"].items()},
            actual_native_replay=b["native_replay"],live=b["live"],logical_checkpoint_and_live_exact=True))
    return dict(status="AUDITED_NATIVE_EXACT_UINT8_CARRIER",source_sha256=rows[0]["source_sha256"],samples=reports,
                G3_tested=False,release_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
