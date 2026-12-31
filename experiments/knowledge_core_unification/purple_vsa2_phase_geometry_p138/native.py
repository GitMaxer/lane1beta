"""Read-only native teacher geometry instrumentation on P135 exact replay."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..purple_vsa2_eos_credit_p135.native import run as p135run
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10481,10487)
ARMS=("stock","eos25")
BLOCKS={"all":None,"afferent":(0,64),"history":(64,128),"transition":(128,384),"population":(384,512)}

def metric(records):
    # P132 call order: 4 old+2 held old,8 new-train,8 new-held,4 old+2 held old.
    train=[x for q in records[6:14] for x in q];held=[x for q in records[14:22] for x in q]
    assert len(records)==28 and all(len(q)==2 for q in records)
    labels=tuple(sorted({q[0]["target"] for q in records[6:14]}));assert len(labels)==4
    def geometry(rs):
        pairs=[];content=[]
        for q in rs:
            a,b=q
            if a["event"] and b["event"] and np.linalg.norm(a["feature"])>1e-12 and np.linalg.norm(b["feature"])>1e-12:
                pairs.append(float(a["feature"]@b["feature"]/(np.linalg.norm(a["feature"])*np.linalg.norm(b["feature"]))))
            if a["event"]:content.append(a)
        within=[];between=[]
        for i,a in enumerate(content):
            for b in content[i+1:]:
                v,w=a["feature"],b["feature"]
                if min(np.linalg.norm(v),np.linalg.norm(w))<=1e-12:continue
                (within if a["target"]==b["target"] else between).append(float(v@w/(np.linalg.norm(v)*np.linalg.norm(w))))
        def med(x):return float(np.median(x)) if x else None
        return dict(onset_eos_cos_median=med(pairs),pairs=len(pairs),onset_within_cos_median=med(within),
                    onset_between_cos_median=med(between),within_pairs=len(within),between_pairs=len(between))
    def fit_eval(task,block):
        if task=="phase":
            tr=train;he=held;classes=(0,1);y=lambda r:r["position"]
        else:
            tr=[r for r in train if r["position"]==0];he=[r for r in held if r["position"]==0];classes=labels;y=lambda r:r["target"]
        def view(r):
            v=r["feature"] if block is None else r["feature"][block[0]:block[1]]
            n=np.linalg.norm(v)
            return v/n if n>1e-12 else None
        tr_ok=[(view(r),y(r)) for r in tr if r["event"] and view(r) is not None]
        if set(y for _,y in tr_ok)!=set(classes):
            return dict(status="insufficient_classes",train=len(tr_ok),held=len(he),correct=0,refused=len(he))
        X=np.array([v for v,_ in tr_ok],dtype=float);Y=np.eye(len(classes))[[classes.index(y) for _,y in tr_ok]]
        W=X.T@np.linalg.solve(X@X.T+.1*np.eye(len(X)),Y)
        hits=wrong=refused=0
        for r in he:
            v=view(r) if r["event"] else None
            if v is None:refused+=1;continue
            z=v@W
            if np.sort(z)[-1]-np.sort(z)[-2]<=1e-12:refused+=1
            elif classes[int(np.argmax(z))]==y(r):hits+=1
            else:wrong+=1
        return dict(status="diagnostic",train=len(tr_ok),held=len(he),correct=hits,wrong=wrong,refused=refused)
    blocks={k:{task:fit_eval(task,b) for task in ("phase","content")} for k,b in BLOCKS.items()}
    def summary(rs):
        out={}
        for pos in (0,1):
            q=[x for x in rs if x["position"]==pos]
            margins=[x["eos_minus_content"] for x in q if x["event"]]
            out[str(pos)]=dict(total=len(q),eventful=sum(x["event"] for x in q),
                                native_correct=sum(x["event"] and x["winner"]==(x["target"] if pos==0 else x["eos"]) for x in q),
                                eos_minus_content_median=float(np.median(margins)) if margins else None,
                                feature_norm_median=float(np.median([np.linalg.norm(x["feature"]) for x in q])))
        return out
    # Export receipts without raw feature/logit tensors.
    receipts=[]
    for group in records:
        receipts.append([{k:v for k,v in x.items() if k!="feature"}|{"feature_sha":sha256(x["feature"].astype("<f4").tobytes()).hexdigest()} for x in group])
    return dict(feature_dimension=len(train[0]["feature"]),geometry_train=geometry(records[6:14]),geometry_held=geometry(records[14:22]),
                native_train=summary(train),native_held=summary(held),diagnostic=blocks,receipts=receipts)

def run(core,seed,arm,torch):
    cls=type(core);orig_teacher=cls.teacher_forced_likelihood;orig_dist=cls._language_token_distribution
    records=[];active=None
    def teacher(self,prompt,reference,**kwargs):
        nonlocal active
        if self is not core:return orig_teacher(self,prompt,reference,**kwargs)
        assert active is None
        target=self.encode_text(reference);assert len(target)==1
        active=dict(rows=[],target=target[0],source=sha256(prompt.encode()).hexdigest())
        try:
            result=orig_teacher(self,prompt,reference,**kwargs)
            assert result["available"]
            rows=active["rows"];assert len(rows)==2
            assert rows[0]["event"]==result["token_rank_trace"][0]["mesh_event_available"]
            assert rows[1]["event"]==result["termination"]["decision_available"]
            records.append(rows)
            return result
        finally:active=None
    def dist(self,q,prefix,pos,*args,**kwargs):
        result=orig_dist(self,q,prefix,pos,*args,**kwargs)
        if self is core and active is not None:
            ids,logits,out,l5=result
            a=self.spiking_language_loop;f=a.last_features.detach().float().cpu().contiguous().numpy().reshape(-1).copy()
            assert np.isfinite(f).all() and len(f)>=512 and len(ids)==len(logits)==50257
            target=active["target"];eos=int(self.eos_token_id);ti=ids.index(target);ei=ids.index(eos)
            ledger=self.last_token_evidence_trace[-1];event=bool(ledger.get("mesh_event_available",False))
            z=logits.detach().float().cpu().numpy()
            r=dict(source=active["source"],position=int(pos),target=int(target),eos=eos,event=event,
                   winner=int(ids[int(np.argmax(z))]) if event else None,eos_minus_content=float(z[ei]-z[ti]) if event else None,
                   mesh_winners=int(a.last_mesh_winner_count),physical_ticks=[int(x.tick_id) for x in out.zone_event_frames],
                   language_onset=bool(getattr(out,"language_onset",False)),feature=f,logit_sha=sha256(z.astype("<f4").tobytes()).hexdigest())
            active["rows"].append(r)
        return result
    cls.teacher_forced_likelihood=teacher;cls._language_token_distribution=dist
    try:r=p135run(core,seed,arm,torch)
    finally:cls.teacher_forced_likelihood=orig_teacher;cls._language_token_distribution=orig_dist
    return dict(replay=r,diagnostic=metric(records))

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seed",type=int,choices=SEEDS,required=True);p.add_argument("--arm",choices=ARMS,required=True)
    a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3])
    assert runtime==("87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71",233)
    seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
    try:
        r=run(core,seed,a.arm,torch)
        a.out.write_text(json.dumps(dict(scope="P138_native_phase_geometry",runtime=runtime,assets=ASSETS,seeds={str(seed):r}),sort_keys=True,indent=2,allow_nan=False)+"\n")
    finally:core.close()
if __name__=="__main__":main()
