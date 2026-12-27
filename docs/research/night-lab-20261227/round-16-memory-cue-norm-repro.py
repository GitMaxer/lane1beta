"""Actual CPU CA3 adapter baseline/candidate arithmetic witness.
No live install, checkpoint, GPU, private data or new threshold.
"""
import json
import subprocess
from types import SimpleNamespace
import torch
import torch.nn.functional as F

from ziwago.cognition.language import ca3_batch as new
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from tools.experiment_ca3_batch import fixture, native_serial, COORD

BASE="0c79da9d3798c06abfe514c7b555b0cef2665e96"
TAGS={0:"live_experience"}

def old_api():
    source=subprocess.check_output(["git","show",BASE+":ziwago/cognition/language/ca3_batch.py"],text=True)
    env={"__name__":"archived_ca3_batch"}
    exec(compile(source,"<exact-base-ca3>", "exec"),env)
    return type("OldAPI",(),{k:staticmethod(env[k]) for k in (
        "binding","compile_append_candidate","stage_candidate","audit_append_candidate",
        "native_cleanup_scores")})()

def owner_sha(x): return data_sha256(export_runtime_tree(x))
def probe(name,kind,row,query,sdr=None):
    v=dict(source_id=name,kind=kind,expected_row=row,cue=query,
           split="heldout",coordinate_sha256=COORD)
    if sdr is not None:v["query_sdr"]=sdr
    return v

def native(owner,q,sdr=None):
    proxy=SimpleNamespace(**{name:getattr(owner,name) for name in new.TENSORS})
    _,poles=ReadoutMath.clean_up_stimulus_in_ca3_attractor(proxy,q,sdr)
    return dict(winner=proxy.last_top_pole_idx,raw_score=float(poles[0][0]) if poles else None)

def get(call):
    try:return dict(accepted=True,value=call())
    except ValueError as ex:return dict(accepted=False,error=str(ex))

def raw(t):return t.detach().contiguous().view(torch.uint8).numpy().tobytes().hex()

def ordinary(apis):
    rows=[]
    for seed in (7,19,31,43):
        for count in (1,5,12):
            base,episodes,novel=fixture(seed=seed,count=count)
            base.w_ca3_sdr[0,0]=-0.
            # Genuine high/low but usable magnitudes; no stable norm rewrite.
            if count!=1:episodes[0]["cue"]*=1e15
            if count==12:episodes[-1]["cue"]*=1e-5
            anchor=owner_sha(base)
            serial=native_serial(base,episodes);serial_anchor=owner_sha(serial)
            probes=[probe("retained","retention",0,base.w_ca3_attractors[0]+.01*novel,torch.zeros(2048)),
                    probe("absent","abstention",-1,novel,torch.zeros(2048))]
            probes.extend(probe("new-"+str(i),"acquisition",i+1,ep["cue"]+(.01*float(ep["cue"].norm()))*novel,
                 serial.w_ca3_sdr[i+1].clone() if i%2 else None) for i,ep in enumerate(episodes))
            ph=data_sha256(tuple(probes))
            q=torch.stack([base.w_ca3_attractors[0],episodes[0]["cue"],novel,torch.zeros(64),
                           episodes[-1]["cue"]*1e-6])
            s=torch.stack([serial.w_ca3_sdr[0],serial.w_ca3_sdr[1]*1e15,torch.zeros(2048),
                           torch.zeros(2048),serial.w_ca3_sdr[-1]])
            out=[]
            for api in apis:
                package=api.compile_append_candidate(base,episodes,TAGS,coordinate_sha256=COORD)
                staged=api.stage_candidate(base,package,TAGS,coordinate_sha256=COORD)
                audit=api.audit_append_candidate(base,package,TAGS,probes,
                     coordinate_sha256=COORD,expected_probes_sha256=ph)
                scores={}
                for kind,qs in (("continuous",None),("hybrid",s)):
                    score,ids=api.native_cleanup_scores(serial,q,qs)
                    scores[kind]=dict(raw_scores=raw(score),raw_ids=raw(ids),
                                      scores=score.tolist(),ids=ids.tolist())
                assert data_sha256(staged)==data_sha256({**{k:getattr(serial,k) for k in new.TENSORS},
                                                       "w_ca3_episode_links":serial.w_ca3_episode_links})
                assert owner_sha(base)==anchor and owner_sha(serial)==serial_anchor
                out.append(dict(package_sha=data_sha256(package),stage_sha=data_sha256(staged),
                    audit=audit,scores=scores,owner_sha=anchor,serial_sha=serial_anchor))
            assert out[0]==out[1]
            rows.append(dict(seed=seed,count=count,identical=out[0]))
    return rows

def adversarial(apis):
    base,episodes,novel=fixture(count=1)
    anchor=owner_sha(base)
    serial=native_serial(base,episodes)
    package=new.compile_append_candidate(base,episodes,TAGS,coordinate_sha256=COORD)
    known=episodes[0]["cue"]+.01*novel
    large=known*1e21
    w=F.normalize(base.w_ca3_attractors[0],dim=0)
    tangent=F.normalize(novel-(novel@w)*w,dim=0)
    q=.01001*w+(1-.01001**2)**.5*tangent
    sdr=base.w_ca3_sdr[0].clone()
    massive=sdr*1e21
    scenarios=dict(raw_cue=(large,None),weighted_sdr=(q,massive))
    out=dict(overflow_observations=dict(raw_entries_finite=bool(torch.isfinite(large).all()),
                    raw_fp32_norm=str(large.norm().item()),
                    normalized_nonzero=int(F.normalize(large,dim=0).count_nonzero()),
                    known_native=native(serial,known),huge_native=native(serial,large),
                    sdr_entries_finite=bool(torch.isfinite(massive).all()),
                    normal_sdr_native=native(serial,q,sdr),huge_sdr_native=native(serial,q,massive),
                    weighted_query_fp32_norm=str((massive/serial.sdr_column_usage.sqrt()+1e-8).norm().item())))
    for name,(bad,s) in scenarios.items():
        probes=[probe("retained","retention",0,base.w_ca3_attractors[0]+.01*novel),
                probe("acquired","acquisition",1,known),
                probe("absent","abstention",-1,bad,s)]
        ph=data_sha256(tuple(probes))
        out[name]={}
        for api,label in zip(apis,("baseline","candidate")):
            result=get(lambda:api.audit_append_candidate(base,package,TAGS,probes,
                         coordinate_sha256=COORD,expected_probes_sha256=ph))
            assert owner_sha(base)==anchor
            result["receiver_sha"]=anchor;out[name][label]=result
    episodes[0]["cue"]=large
    out["compiler"]={}
    for api,label in zip(apis,("baseline","candidate")):
        result=get(lambda:api.compile_append_candidate(base,episodes,TAGS,coordinate_sha256=COORD))
        if result["accepted"]:
            invalid=result.pop("value")
            result["new_pole_nonzero"]=int(invalid["payload"]["w_ca3_attractors"][1].count_nonzero())
            result["stage"]=get(lambda:api.stage_candidate(base,invalid,TAGS,coordinate_sha256=COORD))
            assert not result["stage"]["accepted"]
        assert owner_sha(base)==anchor
        result["receiver_sha"]=anchor;out["compiler"][label]=result
    # Structural state remains allowed in cold mode, but a hybrid query
    # consumes a bad finite legacy SDR row whose actual weighted norm is inf.
    bad_bank,eps,novel=fixture(count=1)
    bad_bank.w_ca3_sdr[0,0]=1e21
    bank_anchor=owner_sha(bad_bank)
    pack=new.compile_append_candidate(bad_bank,eps,TAGS,coordinate_sha256=COORD)
    probes=[probe("retained","retention",0,bad_bank.w_ca3_attractors[0]+.01*novel),
            probe("acquired","acquisition",1,eps[0]["cue"]+.01*novel),
            probe("absent","abstention",-1,novel,torch.zeros(2048))]
    ph=data_sha256(tuple(probes))
    out["weighted_bank"]={}
    for api,label in zip(apis,("baseline","candidate")):
        results={}
        for kind,sdr in (("cold",None),("hybrid",torch.ones(1,2048))):
            a=get(lambda:api.native_cleanup_scores(bad_bank,bad_bank.w_ca3_attractors[:1],sdr))
            if a["accepted"]:
                vs,ids=a.pop("value")
                a["scores"]=vs.tolist();a["ids"]=ids.tolist()
            results[kind]=a
        results["audit"]=get(lambda:api.audit_append_candidate(bad_bank,pack,TAGS,probes,
                             coordinate_sha256=COORD,expected_probes_sha256=ph))
        results["receiver_sha"]=owner_sha(bad_bank)
        assert results["receiver_sha"]==bank_anchor
        out["weighted_bank"][label]=results

    return out

if __name__=="__main__":
    torch.set_num_threads(1)
    apis=(old_api(),new)
    print(json.dumps(dict(base=BASE,ordinary=ordinary(apis),adversarial=adversarial(apis)),
                     sort_keys=True,indent=2,allow_nan=False))
