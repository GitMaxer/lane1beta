"""Independent receipt, ranking, budget and native unscoped replay audit."""
from __future__ import annotations

import argparse
from collections import defaultdict, Counter
import gzip
import hashlib
import json
from pathlib import Path
import math
import numpy as np
import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.organism.trainer_handoff import data_sha256, runtime_source_sha256

MODES=("clean_repeat","noisy_repeat","independent","antithetic")


def unpack(s):
    return int(s,16)


def native_vector(s):
    return torch.from_numpy(np.unpackbits(np.frombuffer(bytes.fromhex(s),dtype=np.uint8)).astype(np.float32)).reshape(1,-1)


def tally(row, label, width, bank, cells):
    result={}
    for channel,bits in (("raw","raw_bits"),("ca3","ca3_bits")):
        v=unpack(row[bits])
        scores=[width-(v^x).bit_count() for x in bank]
        rank=sorted(range(len(scores)),key=lambda i:(-scores[i],i))
        a,b=rank[:2]
        expect=[a if scores[a]>scores[b] else -1,scores[a],scores[a]-scores[b]]
        assert row[channel]==expect
        result[channel]=(expect, None if label<0 else scores[label]/width)
    v=row["concept_scores"]
    order=sorted(range(len(v)),key=lambda i:(-v[i],i))
    a,b=order[:2]
    assert row["concept"]==a
    expect=[cells.index(a) if cells.count(a)==1 else -1,v[a],np.float32(v[a])-np.float32(v[b])]
    assert row["concept_rank"][:2]==expect[:2] and abs(row["concept_rank"][2]-expect[2])<1e-8
    result["concept"]=(row["concept_rank"],None)
    assert data_sha256(native_vector(row["ca3_bits"]))==row["actual_ca3_sha256"]
    return result


def writer_replay(rows,samples,capacity):
    width=len(rows[0]["writer_code"])
    W=torch.zeros(width,width)
    for t,(r,x) in enumerate(zip(rows,samples,strict=True)):
        assert r["before_count"]==t and r["tick"]==t+1
        assert data_sha256(torch.tensor(x,dtype=torch.float32))==r["input_sha256"]
        assert data_sha256(W)==r["pre_auto_sha256"]
        xi=torch.tensor(r["writer_code"],dtype=torch.float32)
        assert set(r["writer_code"])=={-1,1}
        assert data_sha256(xi)==r["code_sha256"]
        if t>=capacity:
            W.mul_(capacity/(capacity+1.))
        assert data_sha256(W)==r["decayed_auto_sha256"]
        # Independent tensor expression for the rank-one increment.
        delta=xi[:,None]*xi[None,:]/width
        delta.fill_diagonal_(0.)
        assert data_sha256(delta)==r["delta_sha256"]
        W=(W+delta).clamp(-1.,1.)
        assert data_sha256(W)==r["after_auto_sha256"]
    return len(rows)


def audit_fixture(f,policies,metrics,calibration,*,modes=MODES,geodesic=False):
    anchors=f["anchors"]
    known=len(anchors)
    n=f["n"]
    width=len(anchors[0]["writer_code"])
    bank=[int.from_bytes(np.packbits(np.asarray(a["writer_code"])>0).tobytes(),"big") for a in anchors]
    cells=[a["concept"] for a in anchors]
    assert [a["family"] for a in anchors]==list(range(known))
    centers=np.asarray(f["centers"],dtype=np.float32)
    panel=f["panel"]
    assert len(panel)==(known+8)*10
    hashes=[data_sha256(torch.tensor(q["input"],dtype=torch.float32)) for q in panel]
    trained=set()
    writes=0
    reads=0
    train_geom={}
    def read(stage,mode,receipt):
        nonlocal reads
        assert receipt["physical_ticks"]==len(panel)==len(receipt["rows"])
        reads+=len(panel)
        for t,(q,r,pin) in enumerate(zip(panel,receipt["rows"],hashes,strict=True)):
            assert r["tick"]==receipt["start_tick"]+t+1 and r["input_sha256"]==pin
            assert -1<=q["label"]<known
            for channel,(rank,bitacc) in tally(r,q["label"],width,bank,cells).items():
                label=q["label"];top,score,gap=rank
                p=policies[channel if channel=="concept" else "ca3"]["best"]
                a=top>=0 and gap>0
                b=a and score>=p["threshold"] and gap>=p["margin"]
                group="novel" if label<0 else "old" if label<8 else "new"
                for noise in (None,q["noise"]):
                    k=(f["seed"],f["width"],f["scenario"],mode,stage,channel,group,noise)
                    v=metrics[k];v["n"]+=1
                    for prefix,take in (("u",a),("g",b)):
                        outcome=("unknown" if take else "unknown_abstain") if label<0 else ("correct" if label==top else "wrong") if take else "abstain"
                        v[prefix+"_"+outcome]+=1
                    if bitacc is not None:v["bit_matches"]+=round(bitacc*width);v["bit_total"]+=width
                if channel in ("ca3","concept") and stage!="baseline":
                    calibration[channel].append((label,top,score,gap))
    read("baseline","common",f["baseline"])
    assert f["baseline"]["start_tick"]==known
    for mode in modes:
        arm=f["arms"][mode]
        ex=arm["exposures"];samples=arm["samples"];dist=arm["distractors"]
        order=[i+8 for round_ in f["rounds"] for i in round_]
        assert [x["family"] for x in samples]==order==[r["family"] for r in ex]
        assert [r["family"] for r in dist]==list(range(known,known+8))
        actual=np.asarray([s["input"] for s in samples],dtype=np.float32)
        deviations=actual-centers[order]
        rms=np.sqrt(np.mean(deviations.astype(np.float64)**2,axis=1))
        assert np.allclose(rms,0. if mode=="clean_repeat" else .2,atol=2e-7)
        if geodesic:
            phase_geometry(f,mode,order,actual,centers,arm["geometry"])
        drift=[]
        code_dist=[]
        unique=[]
        for i in range(8,known):
            family=deviations[np.asarray(order)==i]
            drift.append(float(np.linalg.norm(family.mean(0))/math.sqrt(f["width"])))
            if mode=="noisy_repeat":assert np.array_equal(family,np.broadcast_to(family[0],family.shape))
            if mode=="antithetic":assert np.max(np.abs(family.sum(0)))<1e-6
            codes=[r["writer_code"] for r in ex if r["family"]==i]
            unique.append(len({tuple(c) for c in codes}))
            code_dist.extend(sum(a!=b for a,b in zip(c,anchors[i]["writer_code"]))/width for c in codes)
        train_geom[mode]=dict(mean_perturbation_rms=float(np.mean(drift)),mean_writer_distance=float(np.mean(code_dist)),mean_unique_writer_codes=float(np.mean(unique)))
        xs=list(centers[:known])+[s["input"] for s in samples]+list(centers[known:known+8])
        rs=anchors+ex+dist
        writes+=writer_replay(rs,xs,f["capacity"])
        trained.update(r["input_sha256"] for r in rs)
        assert arm["n_stored"]==arm["final_tick"]==known+4*n+8
        assert arm["post"]["start_tick"]==known+4*n
        assert arm["retention"]["start_tick"]==known+4*n+8
        read("post",mode,arm["post"])
        read("retention",mode,arm["retention"])
    assert all(pin not in trained for q,pin in zip(panel,hashes) if q["noise"]>0)
    return dict(seed=f["seed"],width=f["width"],scenario=f["scenario"],writes_including_shared_per_arm=writes,
                actual_training_ticks=writes-(len(modes)-1)*known,reads=reads,canonical_code_unique=len(set(bank)),canonical_cell_unique=len(set(cells)),
                training_geometry=train_geom)



def phase_geometry(f,mode,order,actual,centers,receipts):
    width=f["width"]
    native=Hippocampus(HippocampusCfg(n_ec=width,n_dg=128,n_ca3=128,ca3_steps=6),seed=f["seed"])
    A=np.asarray(f["phase_map"],dtype=np.float64)
    expected=native.grid_freq.double().numpy()[:,None]*native.w_in_ec.double().numpy()
    assert np.array_equal(A,expected)
    for i,y,r in zip(order,actual,receipts,strict=True):
        x=centers[i].astype(np.float64);z=y.astype(np.float64)
        normx=np.linalg.norm(x);normz=np.linalg.norm(z)
        assert abs(normx-normz)/math.sqrt(width)<2e-7
        phase=A@(z*math.sqrt(width)/normz-x*math.sqrt(width)/normx)
        assert abs(np.linalg.norm(phase)/math.sqrt(width)-r["phase_rms"])<1e-12
        a=native.encode_ec(torch.from_numpy(centers[i][None,:])).flatten().double()
        b=native.encode_ec(torch.from_numpy(y[None,:])).flatten().double()
        assert abs(float(torch.nn.functional.cosine_similarity(a,b,dim=0))-r["ec_cos"])<1e-12
        assert abs(np.linalg.norm(z-x)/math.sqrt(width)-r["raw_rms"])<1e-12
        if mode.startswith("low"):
            # Independent verification that the actual realized tangent lies
            # in the low singular subspace of A restricted to x-perp.
            u=x/normx;_,_,V=np.linalg.svd(u[None,:],full_matrices=True)
            B=V[1:].T;_,_,Q=np.linalg.svd(A@B,full_matrices=False)
            low=B@Q[-max(2,(width-1)//4):].T
            tangent=z-u*(u@z)
            residual=tangent-low@(low.T@tangent)
            assert np.linalg.norm(residual)<2e-6*math.sqrt(width)
    if mode.endswith("antithetic"):
        for i in set(order):
            x=centers[i].astype(np.float64)
            pair=actual[np.asarray(order)==i].astype(np.float64)
            for s in (pair[0]+pair[1],pair[2]+pair[3]):
                assert np.linalg.norm(s-x*((s@x)/(x@x)))<2e-6*math.sqrt(width)


def unscoped(f,*,modes=MODES):
    cfg=HippocampusCfg(n_ec=f["width"],n_dg=128,n_ca3=128,ca3_steps=6)
    count=0
    centers=np.asarray(f["centers"],dtype=np.float32)
    known=len(f["anchors"])
    def train(h,inputs,receipts):
        nonlocal count
        for x,r in zip(inputs,receipts,strict=True):
            h.reset_ca3_sequence()
            h.step(torch.tensor(x,dtype=torch.float32),ach=.8,adenosine=0.,learn=True)
            assert data_sha256(h.w_ca3)==r["after_auto_sha256"] and h.last_winner_concept_idx==r["concept"]
            count+=1
    import copy
    common=Hippocampus(cfg,seed=f["seed"])
    train(common,centers[:known],f["anchors"])
    for mode in modes:
        h=copy.deepcopy(common)
        arm=f["arms"][mode]
        train(h,[s["input"] for s in arm["samples"]],arm["exposures"])
        for stage in ("post","retention"):
            if stage=="retention":train(h,centers[known:known+8],arm["distractors"])
            query=copy.deepcopy(h)
            for q,r in zip(f["panel"],arm[stage]["rows"],strict=True):
                o=query.step(torch.tensor(q["input"],dtype=torch.float32),ach=.8,adenosine=0.,learn=False)
                assert data_sha256(o.ca3)==r["actual_ca3_sha256"] and query.last_winner_concept_idx==r["concept"]
                count+=1
    return count


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dev",type=Path,required=True);p.add_argument("--held",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with gzip.open(a.dev,"rt") as s:dev=json.load(s)
    with gzip.open(a.held,"rt") as s:held=json.load(s)
    assert runtime_source_sha256()==dev["source_sha256"]==held["source_sha256"]
    assert hashlib.sha256(a.dev.read_bytes()).hexdigest()==held["dev_sha256"]
    assert dev["policies"]==held["policies"]
    ps=dev["policies"]
    dmetrics=defaultdict(Counter);dcal=defaultdict(list)
    da=[audit_fixture(f,ps,dmetrics,dcal) for f in dev["development"]]
    for channel,p in ps.items():
        count=dcal[channel]
        for trial in p["grid"]:
            got=Counter()
            for label,top,score,gap in count:
                take=top>=0 and gap>0 and score>=trial["threshold"] and gap>=trial["margin"]
                got[("unknown" if take else "unknown_abstain") if label<0 else ("correct" if top==label else "wrong") if take else "abstain"]+=1
            assert all(got[k]==trial[k] for k in ("correct","wrong","abstain","unknown","unknown_abstain"))
        assert p["best"]==max((t for t in p["grid"] if not t["wrong"] and not t["unknown"]),key=lambda t:(t["correct"],t["threshold"],t["margin"]))
    metrics=defaultdict(Counter);hcal=defaultdict(list)
    ha=[audit_fixture(f,ps,metrics,hcal) for f in held["held"]]
    combined=defaultdict(Counter)
    for k,v in metrics.items():
        combined[k[3:]].update(v)
    for row in held["summary"]:
        v=combined[(row["mode"],row["stage"],row["channel"],row["group"],row["noise"])]
        assert v["n"]==row["n"]
        for key,prefix in (("guarded","g"),("unguarded","u")):
            assert all(v[prefix+"_"+field]==val for field,val in row[key].items())
    result=dict(source_sha256=held["source_sha256"],dev_sha256=held["dev_sha256"],
                held_sha256=hashlib.sha256(a.held.read_bytes()).hexdigest(),dev=da,held=ha,
                unscoped_replayed_ticks=unscoped(held["held"][0]),
                metrics=[dict(seed=k[0],width=k[1],scenario=k[2],mode=k[3],stage=k[4],channel=k[5],group=k[6],noise=k[7],**v) for k,v in metrics.items()],
                aggregate=[dict(mode=k[0],stage=k[1],channel=k[2],group=k[3],noise=k[4],**v) for k,v in combined.items()])
    with a.out.open("x") as s:json.dump(result,s,separators=(",",":"),allow_nan=False)
    print("AUDIT",sum(x["actual_training_ticks"] for x in da+ha),"writes",sum(x["reads"] for x in da+ha),"reads",result["unscoped_replayed_ticks"],"unscoped replay ticks")
    for row in result["aggregate"]:
        if row["noise"] is None:print(row)

if __name__=="__main__":main()
