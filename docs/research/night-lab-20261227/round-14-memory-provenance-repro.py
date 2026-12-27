"""Public CA3 staging provenance re-execution on the actual native readout.
Uses exact source at base commit and current code on the same toy owner.
No installer, checkpoints or GPU.
"""
from copy import deepcopy
import json
import subprocess
import torch

from ziwago.cognition.language import ca3_batch as new
from ziwago.organism.slot_binding import fingerprint_tensor
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree
from tools.experiment_ca3_batch import fixture, COORD, native_serial

BASE="dc442fcebc97d23aa29ef7a722ead54165440213"
TAGS={0:"live_experience"}
def old_module():
    env={"__name__":"archived_ca3_batch"}
    source=subprocess.check_output(["git","show",BASE+":ziwago/cognition/language/ca3_batch.py"],text=True)
    exec(compile(source,"<exact-base-ca3>", "exec"),env)
    return type("OldAPI",(),{k:staticmethod(env[k]) for k in (
        "binding","compile_append_candidate","stage_candidate","audit_append_candidate")})()

def owner_sha(x):return data_sha256(export_runtime_tree(x))
def rehash(package):
    m=package["manifest"];p=package["payload"]
    m["fields"]={k:fingerprint_tensor(p[k]) for k in new.TENSORS}
    m["links"]={str(k):v for k,v in p["w_ca3_episode_links"].items()}
    m["payload_sha256"]=new._hash({k:v for k,v in m.items() if k!="payload_sha256"})

def probe(name,kind,row,query):
    return dict(source_id=name,kind=kind,expected_row=row,cue=query,
                split="heldout",coordinate_sha256=COORD)

def obtain(call):
    try:
        ret=call()
    except ValueError as ex:
        return {"accepted":False,"error":str(ex)}
    return {"accepted":True,"result":ret}

def main():
    old=old_module()
    torch.set_num_threads(1)
    results,adverse=[],{}
    for seed in (7,19,31,43):
        for count in (1,4,12):
            base,episodes,novel=fixture(seed=seed,count=count)
            base.w_ca3_sdr[0,0]=-0.
            sha=owner_sha(base)
            probes=[probe("retained","retention",0,base.w_ca3_attractors[0]+.01*novel),
                    probe("absent","abstention",-1,novel)]
            probes.extend(probe("new-"+str(i),"acquisition",i+1,ep["cue"]+.01*novel)
                          for i,ep in enumerate(episodes))
            ph=data_sha256(tuple(probes))
            outputs=[]
            for api in (old,new):
                package=api.compile_append_candidate(base,episodes,TAGS,coordinate_sha256=COORD)
                staged=api.stage_candidate(base,package,TAGS,coordinate_sha256=COORD)
                audit=api.audit_append_candidate(base,package,TAGS,probes,
                     coordinate_sha256=COORD,expected_probes_sha256=ph)
                serial=native_serial(base,episodes)
                serial_fields={name:fingerprint_tensor(getattr(serial,name)) for name in new.TENSORS}
                staged_fields={name:fingerprint_tensor(staged[name]) for name in new.TENSORS}
                assert serial_fields==staged_fields
                assert staged["w_ca3_episode_links"]==serial.w_ca3_episode_links
                assert owner_sha(base)==sha
                outputs.append(dict(package_sha=data_sha256(package),stage_sha=data_sha256(staged),
                    fields=staged_fields,manifest=package["manifest"],audit=audit,owner_sha=sha,
                    signed_zero=bool(torch.signbit(staged["w_ca3_sdr"][0,0]))))
            assert outputs[0]==outputs[1]
            results.append(dict(seed=seed,count=count,identical=outputs[0]))
    base,episodes,novel=fixture(count=2)
    base.w_ca3_sdr[0,0]=-0.
    sha=owner_sha(base)
    package=new.compile_append_candidate(base,episodes,TAGS,coordinate_sha256=COORD)
    broken=deepcopy(package);broken["payload"]["w_ca3_sdr"][0,0]=0.;rehash(broken)
    rec={}
    for api,name in ((old,"baseline"),(new,"candidate")):
        v=obtain(lambda:api.stage_candidate(base,broken,TAGS,coordinate_sha256=COORD))
        if v["accepted"]:
            stage=v.pop("result")
            v["staged_retained_sha"]=fingerprint_tensor(stage["w_ca3_sdr"][:1])["sha256"]
            v["retained_signbit"]=bool(torch.signbit(stage["w_ca3_sdr"][0,0]))
        v["owner_sha"]=owner_sha(base)
        rec[name]=v
    assert owner_sha(base)==sha
    adverse["rehashed_retained_zero"]=dict(old_sha=fingerprint_tensor(base.w_ca3_sdr)["sha256"],**rec)
    for mode in ("raw_training_rescaled","heldout_duplicate_rescaled"):
        probes=[probe("retained","retention",0,base.w_ca3_attractors[0]+.01*novel),
                probe("acquired0","acquisition",1,episodes[0]["cue"]+.01*novel),
                probe("acquired1","acquisition",2,episodes[1]["cue"]+.01*novel),
                probe("absent","abstention",-1,novel)]
        if mode=="raw_training_rescaled":probes[1]["cue"]=2*episodes[0]["cue"]
        else:probes.append(probe("pseudo-independent","acquisition",1,2*probes[1]["cue"]))
        ph=data_sha256(tuple(probes))
        adverse[mode]={}
        for api,name in ((old,"baseline"),(new,"candidate")):
            v=obtain(lambda:api.audit_append_candidate(base,package,TAGS,probes,
                  coordinate_sha256=COORD,expected_probes_sha256=ph))
            v["owner_sha"]=owner_sha(base);adverse[mode][name]=v
        assert owner_sha(base)==sha
    print(json.dumps({"base":BASE,"ordinary":results,"adversarial":adverse},sort_keys=True,indent=2))

if __name__=="__main__":main()
