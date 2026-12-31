"""Detached pair-supervised grammatical role orientation experiment.

Observed proper-name boundaries (capitalization in this authored fixture)
are an explicit typing aid, not grammatical roles. Numeric mention graph
and context spans contain no token IDs, voice tags or target labels. The
learner aligns context-pair supervision across observed graph signatures,
learns one latent signed orientation by a spectral paired moment, and
learns the graph/orientation -> role label mapping from fit only.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from .role_order_producer import _cos
from .role_order_bpe import NAMES, KNOWN, UNKNOWN, ASSETS

SEEDS=(8881,8893,8903)
PROJ=np.random.default_rng(20261230).normal(size=(24,192))/np.sqrt(24)
RECODE=np.random.default_rng(42).permutation(24)
ARMS=("last","mean","first","all","full","length","graph","last_shuffled","last_recode")
CLAUSES={
 "fit":(("seen","near dawn","called","after lunch"),("greeted","outside","noticed","afterward"),
        ("followed","before noon","reached","later"),("invited","to dinner","welcomed","inside")),
 "cal":(("contacted","yesterday","assisted","today"),("observed","near the station","encouraged","later")),
 "test":(("approached","outside the building","telephoned","shortly before sunset"),
         ("encountered","during the meeting","congratulated","that evening"),
         ("met","on the road","visited","after dusk"))
}

def unit(x):
    return x/max(np.linalg.norm(x),1e-12)

def clause(a,b,verb,tail,voice,split,i):
    if split=="fit":pre=("had just ","was ") if i%2==0 else ("had already ","got ")
    elif split=="cal":pre=("had very recently ","had been ")
    else:pre=("has now ","was ") if i%2==0 else ("will soon have ","will be ")
    return f"{a} {pre[int(voice)]}{verb}{' by' if voice else ''} {b} {tail}"

def paraphrase(a,b,verb,noun,tail,voice):
    # Different surface grammar, no "by": receipt of an action from an actor.
    return (f"{a} received {noun} from {b} {tail}" if voice else
            f"{a} had recently {verb} {b} {tail}")


def feature(tokens,mask,mode,*,permutation=None):
    v=np.asarray(tokens,dtype=float);mask=np.asarray(mask)
    if (v.ndim!=2 or v.shape[1]!=64 or not 2<=len(v)<=32 or not np.isfinite(v).all()
        or np.max(np.abs(v))>1e6 or np.min(np.linalg.norm(v,axis=1))<=1e-12
        or mask.dtype!=np.bool_ or mask.shape!=(len(v),) or mode not in ARMS):
        raise ValueError("explicit numerical token views and observed mention mask")
    if mode=="last_shuffled":
        p=np.asarray(permutation)
        if p.shape!=(len(v),) or p.dtype.kind not in "iu" or not np.array_equal(np.sort(p),np.arange(len(v))):
            raise ValueError("exact shuffle")
        v=v[p];mask=mask[p]
    elif permutation is not None:raise ValueError("permutation is a control only")
    ix=np.flatnonzero(mask)
    if len(ix)!=4:return None
    # Six observed pair indicators; not a hard-coded semantic role assignment.
    sig=tuple((_cos(v[ix])[np.triu_indices(4,1)]>=.90).tolist())
    spans=[]
    for a,b in (ix[:2],ix[2:]):
        z=v[a+1:b]
        if len(z)==0:return None
        if mode=="graph":span=np.ones(1)
        elif mode=="length":span=np.array([len(z)/16.,1.])
        else:
            z=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
            if mode.startswith("last"):span=unit(PROJ[:,:64]@z[-1])
            elif mode=="first":span=unit(PROJ[:,:64]@z[0])
            elif mode=="mean":span=unit(PROJ[:,:64]@unit(z.mean(0)))
            else:
                span=np.concatenate([unit(z.mean(0)),z[0],z[-1]])/np.sqrt(3)
                if mode!="full":span=unit(PROJ@span)
            if mode=="last_recode":span=span[RECODE]
        spans.append(span)
    return sig,*spans


def make_panel(core,seed):
    pool=[n for n in dict.fromkeys(NAMES.split()) if len(core.encode_text(n))==1]
    if len(pool)<288:raise RuntimeError("single-token name inventory")
    names=np.random.default_rng(seed+51007).permutation(pool)[:288].reshape(72,4)
    name_ids=np.array([[core.encode_text(n)[0] for n in row] for row in names])
    if len(set(name_ids.ravel()))!=288:raise RuntimeError("name token alias")
    out={s:[] for s in ("fit","cal","test","paraphrase")}
    seen=set();input_hash=sha256();lengths={k:[] for k in out};span_lengths={k:{} for k in out}
    def add(s,i,text,y):
        h=sha256(text.encode()).hexdigest()
        if h in seen:raise RuntimeError("duplicate clause")
        seen.add(h);ids=core.encode_text(text)
        v=np.stack([core.get_vec64(t).detach().float().cpu().contiguous().numpy() for t in ids]).astype(float)
        # Casing is an observed lexical boundary cue; no participant identity
        # or grammatical agency enters the model, not an automatic NER claim.
        mask=np.array([core.decode_token(t).strip().isalpha() and
                       core.decode_token(t).strip()[:1].isupper() for t in ids],bool)
        if mask.sum()!=4:raise RuntimeError("fixture mention boundary count")
        p=np.random.default_rng(seed*10000+i).permutation(len(ids))
        feats={arm:feature(v,mask,arm,permutation=p if arm=="last_shuffled" else None) for arm in ARMS}
        # Only numeric features, externally observed semantic relation label,
        # source group and receipt. Voice/style tags never enter fitting.
        out[s].append((i,y,feats,h));lengths[s].append(len(ids))
        q=np.flatnonzero(mask);key=f"{q[1]-q[0]-1},{q[3]-q[2]-1}"
        span_lengths[s][key]=span_lengths[s].get(key,0)+1
        input_hash.update(bytes.fromhex(h));input_hash.update(np.asarray(ids,dtype="<u4").tobytes())
        input_hash.update(v.astype("<f4").tobytes());input_hash.update(mask.tobytes())
    for i,ns in enumerate(names):
        split="fit" if i<24 else "cal" if i<48 else "test"
        c=CLAUSES[split][i%len(CLAUSES[split])]
        for j,pat in enumerate(KNOWN+UNKNOWN):
            x=[ns[k] for k in pat]
            for v1 in (False,True):
                for v2 in (False,True):
                    text=clause(*x[:2],*c[:2],v1,split,i)+"; "+clause(*x[2:],*c[2:],v2,split,i)+"."
                    # External annotation from authored true participant
                    # relations, not a feature or a rule used by prediction.
                    first=x[1::-1] if v1 else x[:2]
                    second=x[3:1:-1] if v2 else x[2:]
                    y=(2 if first[0]==first[1] and second[0]==second[1] else
                       0 if first==second else 1 if first==second[::-1] else -1)
                    add(split,i,text,y)
                    if split=="test":
                        text=paraphrase(*x[:2],"called","a call","after lunch",v1)+"; "+paraphrase(*x[2:],"visited","a visit","later",v2)+"."
                        add("paraphrase",i,text,y)
    stats=dict(groups={"fit":24,"cal":24,"test":24},names=288,name_token_overlap=0,
               input_sha=input_hash.hexdigest(),texts=len(seen),
               token_lengths={s:{"n":len(v),"min":min(v),"max":max(v)} for s,v in lengths.items()},
               span_length_counts=span_lengths,
               name_split_sha={s:sha256(name_ids[a:b].astype("<u4").tobytes()).hexdigest()
                               for s,a,b in (("fit",0,24),("cal",24,48),("test",48,72))})
    return out,stats


def evaluate(data,arm):
    for part in ("fit","cal","test","paraphrase"):
        if len({r[3] for r in data[part]})!=len(data[part]):raise ValueError("duplicate source receipt")
    groups={s:{r[0] for r in data[s]} for s in ("fit","cal","test")}
    if any(groups[a]&groups[b] for a,b in (("fit","cal"),("fit","test"),("cal","test"))):
        raise ValueError("source group split overlap")
    if len({r[3] for part in data.values() for r in part})!=sum(map(len,data.values())):
        raise ValueError("source receipt split overlap")
    train=[r for r in data["fit"] if r[1]>=0 and r[2][arm] is not None]
    by={}
    for group,y,feat,_ in train:by.setdefault(feat[arm][0],[]).append((group,y,*feat[arm][1:]))
    const={};binary={}
    def key(a,b):return (a.astype("<f8").tobytes(),b.astype("<f8").tobytes())
    for sig,v in by.items():
        labels=sorted(set(r[1] for r in v));groups=set(r[0] for r in v)
        if len(groups)<8:continue
        if len(labels)==1:const[sig]=labels[0];continue
        if len(labels)!=2:continue
        local={}
        for g,y,a,b in v:local.setdefault(key(a,b),set()).add(1 if y==labels[0] else -1)
        if any(len(s)!=1 for s in local.values()):continue
        binary[sig]=(labels,v,{k:next(iter(w)) for k,w in local.items()})
    def refused(reason):
        def abstained(part):
            known=sum(r[1]>=0 for r in data[part]);unknown=len(data[part])-known
            return dict(known=known,unknown=unknown,correct=0,wrong=0,
                        accepted_unknown=0,refused_known=known,raw_correct=None)
        return {"fit_refused":reason,"gate_enabled":False,"held_gate":False,
                "cal":abstained("cal"),"held":abstained("test"),"paraphrase":abstained("paraphrase")}
    if not binary:return refused("no consistent binary context-pair labels")
    ref=max(binary,key=lambda k:len(binary[k][2]));ref_map=binary[ref][2]
    targets=[];maps={};alignment=[]
    for sig,(labels,rows,local) in binary.items():
        overlap=sorted(set(local)&set(ref_map));agree=sum(local[k]*ref_map[k] for k in overlap)
        if len(overlap)<4 or abs(agree)!=len(overlap):continue
        align=1 if agree>0 else -1
        maps[sig]={align:labels[0],-align:labels[1]}
        alignment.append({"signature":sig,"exact_shared_context_pairs":len(overlap),"orientation":align})
        for g,y,a,b in rows:targets.append((g,align*(1 if y==labels[0] else -1),a,b))
    if not targets:return refused("no shared-context alignment")
    group_counts={g:sum(x[0]==g for x in targets) for g,*_ in targets}
    A=np.stack([r[2] for r in targets]);B=np.stack([r[3] for r in targets])
    Y=np.array([r[1] for r in targets]);weights=np.array([1/group_counts[r[0]] for r in targets])
    cross=A.T@((weights*Y)[:,None]*B);M=(cross+cross.T)/2.
    ev,U=np.linalg.eigh(M);k=int(np.argmax(np.abs(ev)))
    if abs(ev[k])<=1e-10:return refused("no identifiable signed context orientation")
    w=U[:,k];orient=1 if ev[k]>=0 else -1
    aa=A@w;bb=B@w
    vals=np.unique(np.r_[aa,bb]);thresholds=(vals[:-1]+vals[1:])*.5
    def objective(t):
        pp=orient*np.where((aa-t)*(bb-t)>=0,1,-1)
        corr=pp==Y;margin=np.minimum(abs(aa-t),abs(bb-t))
        return (-float(np.sum(weights*corr)), -float(np.min(margin[corr])) if corr.any() else 0.,float(t))
    if not len(thresholds):return refused("constant context orientation")
    t=min(thresholds,key=objective)
    if -objective(t)[0]<.8*weights.sum():return refused("fit parity coverage")
    def predict(rows):
        out=[]
        for gr,y,feat,_ in rows:
            v=feat[arm]
            if v is None:out.append((-1,0.,np.inf));continue
            sig,a,b=v
            if sig in const:out.append((const[sig],1e6,0.));continue
            if sig not in maps:out.append((-1,0.,np.inf));continue
            p,q=float(a@w-t),float(b@w-t)
            label=maps[sig][orient*(1 if p*q>=0 else -1)]
            d=max(float(np.min(np.linalg.norm(A-a,axis=1))),float(np.min(np.linalg.norm(B-b,axis=1))))
            out.append((label,min(abs(p),abs(q)),d))
        return np.array(out)
    cal=predict(data["cal"]);y=np.array([r[1] for r in data["cal"]]);known=y>=0;good=known&(cal[:,0]==y)
    if known.sum()==0 or (~known).sum()==0:raise ValueError("positive and unknown calibration required")
    best=None
    for margin in np.quantile(cal[good,1],[0.,.05,.1,.25,.5]) if good.any() else []:
        for radius in np.quantile(cal[good,2],[.8,.9,.95,1.]) if good.any() else []:
            ok=(cal[:,0]>=0)&(cal[:,1]>=max(margin,1e-10)-1e-12)&(cal[:,2]<=radius+1e-12)
            correct=(ok&good).sum();bad=(ok&~good).sum()
            if bad>0 or correct/known.sum()<.8:continue
            candidate=(-correct,radius,-margin)
            if best is None or candidate<best:best=candidate
    def score(split):
        test=predict(data[split]);yy=np.array([r[1] for r in data[split]]);kk=yy>=0
        ok=np.zeros(len(yy),bool) if best is None else (test[:,0]>=0)&(test[:,1]>=max(-best[2],1e-10)-1e-12)&(test[:,2]<=best[1]+1e-12)
        return dict(known=int(kk.sum()),unknown=int((~kk).sum()),
            correct=int((ok&kk&(test[:,0]==yy)).sum()),wrong=int((ok&kk&(test[:,0]!=yy)).sum()),
            accepted_unknown=int((ok&~kk).sum()),refused_known=int((~ok&kk).sum()),
            raw_correct=int((kk&(test[:,0]==yy)).sum()))
    held=score("test")
    return dict(gate_enabled=best is not None,held_gate=held["correct"]>=.8*held["known"] and not held["wrong"] and not held["accepted_unknown"],
        fit_parity=float(-objective(t)[0]/weights.sum()),eigenvalue=float(ev[k]),threshold=float(t),
        margin=None if best is None else float(-best[2]),radius=None if best is None else float(best[1]),
        context_dimension=len(w),alignment=alignment,constant_signatures=[list(s) for s in const],
        cal=score("cal"),held=held,paraphrase=score("paraphrase"))


def run(root,seeds):
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    torch.set_num_threads(1)
    for f,h in ASSETS.items():
        if sha256((root/"data/gpt2"/f).read_bytes()).hexdigest()!=h:raise RuntimeError("BPE asset mismatch")
    out={}
    for seed in seeds:
        core=Flat(root,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),
                  speech_representation="coincidence",collect_telemetry=False)
        try:
            def clock():return (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
            def enc_hash():
                v=core.vsa_encoder
                return tuple(sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                             for t in (v.hashed_sdr.micro_weights,v.w_proj,v.base_active_bins))
            before=clock();pins=enc_hash();updates=core.vsa_encoder.hashed_sdr.learn_updates
            data,stats=make_panel(core,seed);after=clock()
            if before!=after or pins!=enc_hash() or updates!=core.vsa_encoder.hashed_sdr.learn_updates:
                raise RuntimeError("physical clock/encoder mutation")
        finally:core.close()
        arms={arm:evaluate(data,arm) for arm in ARMS}
        for field in ("cal","held","paraphrase"):
            if arms["last"].get(field)!=arms["last_recode"].get(field):raise RuntimeError("equal-info recode mismatch")
        out[str(seed)]={"input":stats,"clocks_before":before,"clocks_after":after,"encoder_pins":pins,"arms":arms}
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--out",type=Path);p.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    a=p.parse_args()
    result={"scope":"actual_native_flat_bpe_input_only_authored_typed_mention_boundaries_pair_supervised_role_relations",
            "assets":ASSETS,"seeds":run(a.assets,a.seeds)}
    raw=json.dumps(result,indent=2,allow_nan=False)
    if a.out is None:print(raw)
    else:a.out.write_text(raw+"\n")
