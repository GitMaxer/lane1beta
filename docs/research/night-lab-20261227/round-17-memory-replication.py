"""Fresh grammar / fresh seeds, independently replicated native memory probes.
No original checkpoint, G3, GPU, external model, installer or production edits.
"""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import torch
import torch.nn.functional as F

from ziwago.config import HippocampusCfg
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.cognition.language import ca3_batch as current
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.cognition.language.role_alignment import fit_span_alignment, transport_event
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.organism.slot_binding import fingerprint_tensor
from ziwago.organism.trainer_handoff import data_sha256
from tools.experiment_ca3_batch import fixture, native_serial, COORD

# Reuse only the native sensory constructor from R13, not its corpus or rows.
path=Path(__file__).with_name("round-13-memory-alignment.py")
spec=importlib.util.spec_from_file_location("native_sensory_fixture",path)
sensor=importlib.util.module_from_spec(spec);spec.loader.exec_module(sensor)

PRE14="dc442fcebc97d23aa29ef7a722ead54165440213"
PRE16="0c79da9d3798c06abfe514c7b555b0cef2665e96"
SEEDS=(53,67,89,101)
TAGS={0:"live_experience",1:"bootstrap_pack",2:"live_experience"}
def sha(owner):return data_sha256(export_runtime_tree(owner))
def token_bytes(t):return t.detach().contiguous().view(torch.uint8).numpy().tobytes().hex()
def unit(t):return F.normalize(t.double(),dim=0)

def fresh_corpus(n_fit=5,n_eval=8):
    markers=["dispatches","toward","receives","from","halt","unseenPayload","mystery"]
    words=list(markers)
    families=[]
    for i in range(n_fit+n_eval):
        # Variable role widths, distinct filler identities and payloads.
        actor=[f"sender{i}"]+[f"actorAdj{i}_{j}" for j in range((i+1)%3)]
        recipient=[f"recipient{i}"]+[f"recipientAdj{i}_{j}" for j in range((i+2)%3)]
        packet=[f"packet{i}"]+([f"size{i}"] if i%2 else [])
        labels=[f"opaque{i}Forward",f"opaque{i}Reverse"]
        words.extend(actor+recipient+packet+labels)
        families.append((actor,recipient,packet,labels))
    vocab={x:i for i,x in enumerate(words)}
    ids=lambda w:[vocab[x] for x in w]
    def forms(actor,recipient,packet):
        return (ids(actor+["dispatches"]+packet+["toward"]+recipient+["halt"]),
                ids(recipient+["receives"]+packet+["from"]+actor+["halt"]))
    fit=[];test=[]
    for i,(a,b,p,labels) in enumerate(families):
        forward,alternate=forms(a,b,p)
        reverse,alternate_reverse=forms(b,a,p)
        if i<n_fit:fit.append((forward,alternate))
        else:
            test.append(dict(family=i,forward=forward,alternate=alternate,reverse=reverse,
                alternate_reverse=alternate_reverse,targets=ids(labels),
                absent=forms(a,b,["unseenPayload"])[1],
                unknown=ids(b+["mystery"]+p+["from"]+a+["halt"])))
    train_tokens={t for pair in fit for view in pair for t in view}
    hold_tokens={t for r in test for key in ("forward","alternate","reverse","alternate_reverse") for t in r[key]}
    assert train_tokens & hold_tokens == set(ids(markers[:5]))
    assert not {t for r in test for t in r["targets"]} & (train_tokens|hold_tokens)
    return vocab,fit,test


def fresh_role_geometry(seed,n_eval=8):
    v,fit,rows=fresh_corpus(n_eval=n_eval)
    mapping=fit_span_alignment(fit)
    with tempfile.TemporaryDirectory() as tmp:
        core=sensor.make_encoder(v,seed,tmp)
        sensory_sha=sha(core)
        memory=DualHippocampus(HippocampusCfg(n_ec=64,n_dg=256,n_ca3=128),
                              input_dim=64,seed=seed)
        h=memory.episodic
        pairs=[]
        for r in rows:
            qs=[core.compute_stimulus_vec64(r[name]) for name in ("forward","reverse")]
            ids=[]
            for q,target in zip(qs,r["targets"]):
                ec=q.unsqueeze(0);dg=h.dg_code(ec);ca3=torch.relu(dg@h.w_dg_ca3.T)
                h.reset_ca3_sequence();h.ca3_store_pair(ca3,ca3);h.ca3_store(ca3);h.reset_ca3_sequence()
                assert memory.store_episode(ec,dg,ca3,0.,0.,language_payload=
                    {"key":str(target),"query":q,"target_ids":[target]})
                ids.append(h.episodes[-1][5]["dht_episode_id"])
            pairs.append((r,qs,ids))
        anchor=sha(memory)
        def native(q):
            rec=memory.verify(q.unsqueeze(0))
            votes,status,diag=memory.language_evidence(SimpleNamespace(**rec),q,[],return_diagnostics=True)
            out=dict(query_sha=data_sha256(q),ids=rec["recalled_episode_ids"],scores=rec["recall_scores"],
                votes=sorted(votes.items(),key=lambda x:(-x[1],x[0])),status=status,
                owner_sha=sha(memory),sensory_sha=sha(core))
            assert out["owner_sha"]==anchor and out["sensory_sha"]==sensory_sha
            return out
        results=[]
        for r,qs,ids in pairs:
            qf,qr=qs;tf,tr=r["targets"];stop=v["halt"]
            read=DendriticPlateauMatrixReadout(d_vec=64,d_dend=96,max_pos=8,seed=seed)
            p=ReadoutBanks._imprint_ca3_pole(read,F.normalize(qf,dim=0),r["forward"],[tf],1.)
            t=read.register_episode_trace(p,[tf,stop]);before=sha(read)
            append=dict(cue=qr,coordinate_sha256=COORD,stimulus_ids=r["reverse"],
                response_content_ids=[tr],response_ids=[tr,stop],f_mod=1.,
                source_id="reverse",split="train",learning_enabled=True)
            try:
                current.compile_append_candidate(read,[append],{0:"live_experience"},coordinate_sha256=COORD)
                receipt="accepted"
            except ValueError as ex:receipt=str(ex)
            assert sha(read)==before
            p2=ReadoutBanks._imprint_ca3_pole(read,F.normalize(qr,dim=0),r["reverse"],[tr],1.)
            t2=read.register_episode_trace(p2,[tr,stop])
            u,w=unit(qf),unit(qr);mid=unit(u+w);rho=float((mid-u).norm())
            q_alt=core.compute_stimulus_vec64(r["alternate"])
            q_aligned=core.compute_stimulus_vec64(transport_event(r["alternate"],[mapping]))
            q_aligned_reverse=core.compute_stimulus_vec64(transport_event(r["alternate_reverse"],[mapping]))
            assert torch.equal(q_aligned,qf) and torch.equal(q_aligned_reverse,qr)
            obs=dict(forward=native(qf),reverse=native(qr),raw_alternate=native(q_alt),
                     aligned=native(q_aligned),aligned_reverse=native(q_aligned_reverse),
                     midpoint=native(mid.float()),
                     absent=native(core.compute_stimulus_vec64(transport_event(r["absent"],[mapping]))),
                     unknown=native(core.compute_stimulus_vec64(transport_event(r["unknown"],[mapping]))))
            assert obs["forward"]==obs["aligned"] and obs["reverse"]==obs["aligned_reverse"]
            assert transport_event(r["unknown"],[mapping])==r["unknown"]
            results.append(dict(family=r["family"],ids=ids,targets=r["targets"],cos=float(u@w),
                rho=rho,midpoint_distances=[float((unit(mid.float())-z).norm()) for z in (u,w)],
                alternate_chord=float((unit(q_alt)-u).norm()),imprint=[p,p2],trace_status=[t,t2],
                trace_after=read.episode_trace(p),append=receipt,observations=obs))
        assert sha(memory)==anchor and sha(core)==sensory_sha
    return dict(seed=seed,mapping=mapping,vocab=v,fit=fit,eval=rows,results=results,
                owner_sha=anchor,sensory_sha=sensory_sha)


def archived(commit):
    env={"__name__":"archived_ca3_batch"};source=subprocess.check_output(
        ["git","show",commit+":ziwago/cognition/language/ca3_batch.py"],text=True)
    exec(compile(source,"<"+commit+">","exec"),env)
    return type("OldAPI",(),{k:staticmethod(env[k]) for k in (
        "compile_append_candidate","stage_candidate","audit_append_candidate","native_cleanup_scores")})()

def invoke(fn):
    try:return dict(accepted=True,value=fn())
    except ValueError as ex:return dict(accepted=False,error=str(ex))

def probe(name,kind,row,query,sdr=None):
    v=dict(source_id=name,kind=kind,expected_row=row,cue=query,
           split="heldout",coordinate_sha256=COORD)
    if sdr is not None:v["query_sdr"]=sdr
    return v

def rehash(package):
    m=package["manifest"];p=package["payload"]
    m["fields"]={k:fingerprint_tensor(p[k]) for k in current.TENSORS}
    m["links"]={str(k):v for k,v in p["w_ca3_episode_links"].items()}
    m["payload_sha256"]=current._hash({k:v for k,v in m.items() if k!="payload_sha256"})


def adapter_replication(seed,apis):
    base,episodes,novel=fixture(seed=seed,count=7)
    base=native_serial(base,episodes[:2]);episodes=episodes[2:]
    base.w_ca3_sdr[0,0]=-0.
    base.w_ca3_episode_links={0:1,1:2}
    episodes[0]["cue"]*=1e15
    anchor=sha(base)
    serial=native_serial(base,episodes);serial_anchor=sha(serial)
    prior=[probe(f"retained-{i}","retention",i,w+.02*novel,serial.w_ca3_sdr[i].clone() if i%2 else None)
           for i,w in enumerate(base.w_ca3_attractors)]
    new=[probe(f"acquired-{i}","acquisition",3+i,ep["cue"]+.02*ep["cue"].norm()*novel,
               serial.w_ca3_sdr[3+i].clone() if i%2 else None) for i,ep in enumerate(episodes)]
    absent=probe("absent","abstention",-1,novel,torch.zeros(2048))
    inventory=prior+new+[absent]
    dig=data_sha256(tuple(inventory))
    queries=torch.stack([r["cue"] for r in inventory]+[torch.zeros(64)])
    sdr=torch.stack([serial.w_ca3_sdr[0]]*len(inventory)+[torch.zeros(2048)])
    ordinary=[]
    packages={}
    for name,api in apis:
        package=api.compile_append_candidate(base,episodes,TAGS,coordinate_sha256=COORD)
        packages[name]=package
        stage=api.stage_candidate(base,package,TAGS,coordinate_sha256=COORD)
        assert data_sha256(stage)==data_sha256({**{k:getattr(serial,k) for k in current.TENSORS},
                                                 "w_ca3_episode_links":serial.w_ca3_episode_links})
        audit=api.audit_append_candidate(base,package,TAGS,inventory,coordinate_sha256=COORD,
                                          expected_probes_sha256=dig)
        batch={}
        for arm,q_sdr in (("continuous",None),("hybrid",sdr)):
            score,idx=api.native_cleanup_scores(serial,queries,q_sdr)
            batch[arm]=dict(raw_scores=token_bytes(score),raw_idx=token_bytes(idx))
        assert sha(base)==anchor and sha(serial)==serial_anchor
        ordinary.append(dict(package_sha=data_sha256(package),stage_sha=data_sha256(stage),
                             audit=audit,batch=batch,source_sha=anchor,serial_sha=serial_anchor))
    assert ordinary[0]==ordinary[1]==ordinary[2]
    # Fresh adversarial packages or query inventories against each exact API.
    adverse={}
    for name,api in apis:
        package=packages[name]
        broken=deepcopy(package);broken["payload"]["w_ca3_sdr"][0,0]=0.;rehash(broken)
        res=invoke(lambda:api.stage_candidate(base,broken,TAGS,coordinate_sha256=COORD))
        if res["accepted"]:
            stage=res.pop("value");res["retained_signbit"]=bool(torch.signbit(stage["w_ca3_sdr"][0,0]))
        cases={"rehashed_zero":res}
        # Replace first acquisition with exact normalized training direction
        # (scale high but finite norm); no raw training digest reuse.
        dup_train=deepcopy(inventory);dup_train[3]["cue"]=2*episodes[0]["cue"]
        dup_held=deepcopy(inventory);copy_probe=deepcopy(dup_held[3]);copy_probe["source_id"]="duplicated"
        copy_probe["cue"]*=2;dup_held.append(copy_probe)
        raw_huge=deepcopy(inventory)
        # Scale a normal-magnitude training direction to a finite huge vector.
        raw_huge[-1]["cue"]=F.normalize(episodes[0]["cue"],dim=0)*1e21
        assert torch.isfinite(raw_huge[-1]["cue"]).all() and torch.isinf(raw_huge[-1]["cue"].norm())
        # Fixed actual approximately orthogonal query crosses native .01 gate
        # only with informative SDR. Oversized SDR destroys that evidence.
        w=F.normalize(base.w_ca3_attractors[0],dim=0)
        t=F.normalize(novel-(novel@w)*w,dim=0)
        sdr_huge=deepcopy(inventory);sdr_huge[-1]["cue"]=.01001*w+(1-.01001**2)**.5*t
        sdr_huge[-1]["query_sdr"]=base.w_ca3_sdr[0]*1e21
        for key,test in (("train_rescale",dup_train),("heldout_rescale",dup_held),
                         ("raw_norm_overflow",raw_huge),("weighted_sdr_overflow",sdr_huge)):
            r=invoke(lambda:api.audit_append_candidate(base,package,TAGS,test,
                       coordinate_sha256=COORD,expected_probes_sha256=data_sha256(tuple(test))))
            cases[key]=r
        assert sha(base)==anchor and sha(serial)==serial_anchor
        adverse[name]=cases
    return dict(seed=seed,ordinary=ordinary[0],adverse=adverse)


if __name__=="__main__":
    torch.set_num_threads(1)
    apis=(("pre14",archived(PRE14)),("pre16",archived(PRE16)),("current",current))
    print(json.dumps(dict(role=[fresh_role_geometry(s) for s in SEEDS],
                           adapter=[adapter_replication(s,apis) for s in SEEDS]),
                     sort_keys=True,separators=(",",":"),allow_nan=False))
