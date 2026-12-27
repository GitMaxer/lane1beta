"""Actual native controlled cross-slot write admission and ordinary A/B."""
import json
import subprocess
import types
import torch

from test_nightlab_16_cross_slot_ownership import setup, proposal
from ziwago.organism import trainer_handoff as new

BASE="0c79da9d3798c06abfe514c7b555b0cef2665e96"

def run():
    old=types.ModuleType("prior_handoff")
    source=subprocess.check_output(["git","show",BASE+":ziwago/organism/trainer_handoff.py"],text=True)
    exec(compile(source,"<prior-handoff>","exec"),old.__dict__)
    old.runtime_source_sha256=new.runtime_source_sha256
    result={}
    for mode in ("independent","disjoint","overlap"):
        c,a,b,p=setup(mode)
        try:
            before=new.data_sha256(c.export_runtime_state())
            records=[]
            for name,mod in (("prior",old),("candidate",new)):
                start=a.w_slow._version; entered=False; receipt=None; error=None
                export_accepted=False
                try:
                    e=mod.export_module(c,"cortex/0",p); export_accepted=True
                    can=proposal(e,p)
                    with mod.stage_module(c,e,can,disposable=True) as receipt:
                        entered=True
                except mod.HandoffError as exc:
                    error=str(exc)
                after=new.data_sha256(c.export_runtime_state())
                assert after==before
                records.append(dict(implementation=name,export_accepted=export_accepted,
                    entered=entered,receipt=receipt,error=error,shared_version_delta=a.w_slow._version-start,
                    original_sha=before,restored_sha=after))
            if mode != "overlap":
                # R16 separately adds provenance pins to successful receipts;
                # the original exact physical/staged receipt fields must match.
                assert all(records[1]["receipt"][k]==v for k,v in records[0]["receipt"].items())
                assert all(r["entered"] for r in records)
            else:
                assert records[0]["export_accepted"] and not records[0]["entered"]
                assert records[0]["shared_version_delta"]==2
                assert not records[1]["export_accepted"] and records[1]["shared_version_delta"]==0
            result[mode]=records
        finally: c.close()
    return result

if __name__=="__main__":
    torch.set_num_threads(1)
    print(json.dumps(run(),sort_keys=True,allow_nan=False,indent=2))
