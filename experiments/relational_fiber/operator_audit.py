"""RFC18: matched geometric operator controls, recurrent terminal credit,
RFC17 source-bound readout/recurrence, and constructed English role windows.

All recurrent endpoints measured from actual anchor geometry. Hidden
regime and synthetic transition matrices are evaluator-only. No observed
terminal reaches issue or candidate selection.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from semantic_atlas import AnchorStore,RoleBinding,PairSchema
from morphogenesis import design,pair_codes
from semantic_genome import SemanticGenome,chart_features
from genome_homeostasis import HomeostaticGenome
from functional_modularity import ModularGenome
from genome_audit import Generator
from modularity_audit import transformed
from semantic_operators import (OperatorFrame,OperatorMemory,PersistentDecoderAtlas,
                                restore,FIT,SELECT,CAL,MAX_HOPS)

SEEDS=(1913,1931,1933)


class GramWorld:
    """Physical Gram observations; operator laws modify sparse pair values,
    then anchor Cholesky realizes those values before measurement. Unseen
    intermediate truth is never fed to a forecast.
    """
    def __init__(self,frame,seed,features=None,plane=None):
        self.frame=frame;self.rng=np.random.default_rng(seed);self.count=0
        self.features=frame.features if features is None else tuple(features)
        assert all(len(f)==1 for f in self.features)
        self.plane=np.eye(len(self.features)) if plane is None else plane
        self.dim=self.plane.shape[1];self.seed=seed

    def observe(self,x,y,*,prefix="gram"):
        world=f"{prefix}:{self.seed}:{self.count:04}";self.count+=1
        anchors={};before=[];after=[];r=len(self.frame.schema.roles)
        for i,(a,b) in enumerate(zip(x,y)):
            for kind,v,rows in (("x",a,before),("y",b,after)):
                g=np.eye(r)
                for f,value in zip(self.features,v@self.plane.T):
                    j,k=self.frame.schema.pairs[f[0]];g[j,k]=g[k,j]=value
                mat=np.linalg.cholesky(g)
                ids=tuple(f"{world}:{i}:{kind}:{j}" for j in range(r))
                anchors.update(zip(ids,mat));rows.append(RoleBinding(f"{world}:e{i}",world,self.frame.schema.roles,ids))
        store=AnchorStore(world,anchors)
        return self.frame.measure(store,before),self.frame.measure(store,after)

    def draw(self,n):return self.rng.uniform(-.045,.045,(n,self.dim))

    def pairs(self,matrix,n=48):
        result=[]
        for _ in range(FIT+SELECT+CAL):
            x=self.draw(n);y=x@matrix if matrix is not None else self.draw(n)
            result.append(self.observe(x,y,prefix="cal"))
        return result[:FIT],result[FIT:FIT+SELECT],result[-CAL:]

    def path(self,actions,matrices,n=24):
        x=self.draw(n);y=x.copy()
        for a in actions:y=y@matrices[a]
        return self.observe(x,y,prefix="path")


def laws(seed,d):
    rng=np.random.default_rng(seed+101)
    v=rng.normal(size=d);v/=np.linalg.norm(v)
    u=rng.normal(size=d);u-=v*(v@u);u/=np.linalg.norm(u)
    w=rng.normal(size=d);w-=v*(v@w);w/=np.linalg.norm(w)
    w=.35*v+.65*w
    k=rng.normal(size=d);k/=np.linalg.norm(k)
    eye=np.eye(d)
    old=eye+.65*np.outer(v,u)
    new=eye-.65*np.outer(v,u)
    b=eye+.55*np.outer(v,w)
    c=eye+.40*np.outer(k,v)
    return old,new,b,c


def metrics(rows,k):
    rs=[r[k] for r in rows]
    return dict(worlds=len(rs),mse=float(np.mean([r["loss"] for r in rs])),
                persistence=float(np.mean([r["null"] for r in rs])),regret=sum(r["regret"] for r in rs),hard_regret=sum(r["hard_regret"] for r in rs),
                hard_mse=float(np.mean([r["hard_loss"] for r in rs])),
                mixture_worlds=sum(r["mixture"] is not None for r in rs),
                issued=sum(r["issued"] for r in rs),base_macs=sum(r["base_macs"] for r in rs),
                shadow_macs=sum(r["shadow_macs"] for r in rs),mix_macs=sum(r["mix_macs"] for r in rs),base_calls=sum(r["base_calls"] for r in rs),
                shadow_calls=sum(r["shadow_calls"] for r in rs),comparisons=sum(len(r["alternatives"]) for r in rs),
                credit_updates=sum(r["credit_updates"] for r in rs))


def recurrent_run(seed,*,worlds=120):
    schema=PairSchema(tuple(f"s{i}" for i in range(6)),.0005)
    frame=OperatorFrame.coordinates(schema,f"rfc18-gram:{seed}",tuple((i,) for i in range(8)))
    g=GramWorld(frame,seed);old,new,b,c=laws(seed,frame.dim)
    variants={"contextual":OperatorMemory(frame),"global":OperatorMemory(frame,policy="global"),
              "latest":OperatorMemory(frame,policy="latest"),"dense":OperatorMemory(frame,factorization=False),
              "mixture":OperatorMemory(frame,policy="mixture"),"dense_mix":OperatorMemory(frame,policy="mixture",factorization=False)}
    receipts=[]
    for action,matrix in (("a",old),("b",b),("a",new),("c",c),("noise",None)):
        parts=g.pairs(matrix)
        rs={k:m.fit(action,*parts) for k,m in variants.items()}
        receipts.append(dict(action=action,models=rs))
        if action!="noise":assert all(r["accepted"] for r in rs.values()),rs
        else:assert not any(r["accepted"] for r in rs.values()),rs
    m=variants["mixture"]
    initial=m.checkpoint();replica=restore(initial[0],expected_digest=initial[1],frame_id=frame.id)
    snap={"trained":initial[0]};restores=0;rows=[]
    rng=np.random.default_rng(seed+900)
    # Independent blocks and mixed returns; no phase ID used by learner.
    for i in range(worlds):
        if i<32:regime=(i//8)%2;phase="blocks";corrupt=.10
        elif i<88:regime=int(rng.integers(2));phase="mixed";corrupt=.15
        else:regime=int(rng.integers(2));phase="deceptive";corrupt=.50
        observed=regime if rng.random()>=corrupt else 1-regime
        cue=None if rng.random()<.10 else float(np.clip((2*observed-1)*.8+rng.normal(0,.15),-1.,1.))
        # a always occurs, often repeatedly; b/c order varies.
        path=tuple(map(str,rng.permutation(["a","a","b","c"]+list(rng.choice(["a","b","c"],size=i%3)))))
        x,y=g.path(path,{"a":old if regime==0 else new,"b":b,"c":c})
        t=m.issue(x,path,cue);z=replica.issue(x,path,cue)
        assert t.versions==z.versions and np.array_equal(t.prediction,z.prediction)
        rec=m.observe(t,y);assert rec==replica.observe(z,y)
        result={"mixture":dict(rec)}
        for k in ("contextual","global","latest","dense","dense_mix"):
            q=variants[k];result[k]=dict(q.observe(q.issue(x,path,cue),y))
        # Truth version labels are evaluative only; comparison between
        # policies is on exactly the same observations and actions.
        for k,q in variants.items():
            r=result[k];r["correct_version"]=r["versions"][path.index("a")]==q.actions["a"][regime]
        rows.append(dict(index=i,phase=phase,regime=regime,cue=cue,correct_hint=observed==regime if cue is not None else None,**result))
        if i%20==19:
            # Remove evaluator-only annotations from journal (receipts are
            # independent objects; history must remain immutable).
            blob,h=m.checkpoint()
            # State restored by replay, not directly copied.
            assert replica.checkpoint()==(blob,h)
            replica=restore(blob,expected_digest=h,frame_id=frame.id);restores+=1
            if len(snap)==1:snap["credit"]=blob
    snap["final"]=m.checkpoint()[0]
    assert len(m.operators)==4 and len(m.actions["a"])==2 and "noise" not in m.actions
    # Noncommutativity witnessed on held-out geometry.
    x,_=g.path(("a","b"),{"a":old,"b":b})
    oa=m.operators[m.actions["a"][0]];ob=m.operators[m.actions["b"][0]]
    comm=float(np.mean((m._apply(ob,m._apply(oa,x.values))-m._apply(oa,m._apply(ob,x.values)))**2))
    summary={k:{**metrics(rows,k),"correct_versions":sum(r[k]["correct_version"] for r in rows),
                "operators":len(q.operators),"directions":len(q.directions),
                "fit_coefficients":sum(op.fit_coefficients for op in q.operators.values())} for k,q in variants.items()}
    sections={p:{k:{**metrics([r for r in rows if r["phase"]==p],k),
                  "correct_versions":sum(r[k]["correct_version"] for r in rows if r["phase"]==p)}
                for k in variants} for p in sorted({r["phase"] for r in rows})}
    return dict(seed=seed,worlds=len(rows),events=len(rows)*24,fit_observations=5*7*48,
                noncommutative_mse=comm,restores=restores,receipts=receipts,summary=summary,sections=sections,records=rows),snap


def learned_source(seed):
    g=Generator(seed);base=SemanticGenome.from_morphogenesis(g.warm(),routing=False)
    m=ModularGenome.from_homeostasis(HomeostaticGenome.from_genome(base,hot_limit=5,policy="persistence"),
                                    execution=True,transfer=True)
    for law in ("AX","BX","AY"):
        for _ in range(14):
            s,b,y=transformed(g,law);m.observe(m.issue(s,b),y)
    return g,m


def source_readback(m,store,bindings):
    atlas=PersistentDecoderAtlas(m);keys=tuple(atlas.readouts)
    before=m.checkpoint();pred,work=atlas.predict(store,bindings,keys)
    fs=tuple(sorted({f for c in keys for f in chart_features(m.by_id[c],m.genes)}))
    cols=tuple(sorted({i for f in fs for i in f}));ix=m.schema.indices(cols)
    q=np.asarray([pair_codes(m.schema,store,b,ix) for b in bindings])
    x=design(q,cols,fs,m.schema.step);pos={f:i for i,f in enumerate(fs)}
    maxerr=0.;materialized_macs=0
    for k in keys:
        c=m.by_id[k];gs={j:m.genes[j].contribute(x[:,[pos[f] for f in m.genes[j].features]]) for j in c.genes}
        actual=c.predict(gs)
        maxerr=max(maxerr,float(np.max(np.abs(actual-pred[k]))))
        np.testing.assert_allclose(actual,pred[k],atol=2e-12,rtol=0.)
        materialized_macs+=len(bindings)*sum(m.genes[j].weights.size for j in c.genes)
    assert m.checkpoint()==before and atlas.source_blob==before[0]
    return dict(readouts=len(keys),source_genes=len(m.genes),shared_atoms=len(atlas.atoms),
                max_difference=maxerr,source_unchanged=True,materialized_macs=materialized_macs,**work)


def source_run(seed):
    g,m=learned_source(seed);s,bs,_=transformed(g,"A",n=64)
    readout=source_readback(m,s,bs)
    assert readout["readouts"]>=3
    frame=OperatorFrame.from_modular(m,(m.charts[0].id,))
    assert frame.dim==2 and all(len(f)==1 for f in frame.features)
    # A two-dimensional independent evaluator plane in the physically
    # realized four original pair coordinates. Require a well-conditioned
    # restriction of the already-learned atom frame; this is a controlled
    # identifiable-subspace test, not natural distribution performance.
    rng=np.random.default_rng(seed+77);right=np.column_stack([c.vector for c in frame.channels])
    assert all(c.features==frame.features for c in frame.channels)
    for attempts in range(1,65):
        plane=np.linalg.qr(rng.normal(size=(len(frame.features),2)))[0]
        if np.linalg.cond(plane.T@right)<2.5:break
    else:raise AssertionError("ill-conditioned fixture")
    w=GramWorld(frame,seed+500,plane=plane)
    mats={"p":np.array([[.91,.24],[-.18,.88]]),"q":np.array([[1.,.04],[.32,.82]])}
    r=OperatorMemory(frame,source=m);control=OperatorMemory(frame,source=m,factorization=False)
    fits=[]
    for k,M in mats.items():
        parts=w.pairs(M)
        a=r.fit(k,*parts);b=control.fit(k,*parts)
        assert a["accepted"] and b["accepted"],(a,b)
        fits.append(dict(action=k,adaptive=a,dense=b))
    before=m.checkpoint();blob,h=r.checkpoint()
    cp={"trained":blob};replica=restore(blob,expected_digest=h,frame_id=frame.id,source_digest=frame.source_digest)
    results=[];restores=0
    for j in range(36):
        path=tuple(map(str,rng.choice(["p","q"],size=2+j%5)))
        x,y=w.path(path,mats)
        t=r.issue(x,path);z=replica.issue(x,path)
        assert np.array_equal(t.prediction,z.prediction)
        rr=r.observe(t,y);assert rr==replica.observe(z,y)
        dd=control.observe(control.issue(x,path),y)
        results.append(dict(path=path,adaptive=rr,dense=dd))
        if j%12==11:
            blob,h=r.checkpoint();assert replica.checkpoint()==(blob,h)
            replica=restore(blob,expected_digest=h,frame_id=frame.id,source_digest=frame.source_digest);restores+=1
    assert m.checkpoint()==before and r.source_blob==before[0]
    cp["final"]=r.checkpoint()[0]
    return dict(seed=seed,worlds=len(results),events=len(results)*24,frame_dim=frame.dim,plane_attempts=attempts,
                readout=readout,operator_count=len(r.operators),source_preserved=True,restores=restores,fit=fits,
                summary={k:metrics(results,k) for k in ("adaptive","dense")},records=results),cp


# English templates authored for this audit. Distinct test lexemes, not a
# downloaded corpus, learned language model, or syntactic parser.
TRAIN=(("gardener","pilot","doctor","chef","carpenter","teacher","farmer","artist"),
       ("guides","greets","helps","visits","watches","thanks","finds","meets"),
       ("visitor","neighbor","student","friend","traveler","sailor","clerk","child"))
TEST=(("scientist","engineer","dancer","singer","writer","mechanic"),
      ("advises","follows","welcomes","observes","invites","supports"),
      ("athlete","curator","captain","musician","journalist","driver"))
PERMS={"swap_02":(2,1,0),"swap_01":(1,0,2)}


class LanguageWindows:
    """Explicit three slots and deterministic lexical identity vectors.
    English words carry no learned semantics in this control. We measure
    whether observed geometry composes ordered role permutations across
    unseen lexical combinations.
    """
    def __init__(self,seed):
        self.rng=np.random.default_rng(seed);self.seed=seed;self.count=0
        self.frame=OperatorFrame.coordinates(PairSchema(("slot0","slot1","slot2"),.002),
                                             f"rfc18-english-diagnostic:{seed}",((0,),(1,),(2,)))

    def vector(self,word):
        n=int.from_bytes(hashlib.sha256((str(self.seed)+":"+word).encode()).digest()[:8],"big")
        return np.random.default_rng(n).normal(size=32)

    def world(self,path,n,*,holdout=False):
        lex=TEST if holdout else TRAIN
        w=f"english:{self.seed}:{self.count:04}";self.count+=1
        anchors={};before=[];after=[];sentences=[]
        for i in range(n):
            words=tuple(str(self.rng.choice(v)) for v in lex)
            ids=tuple(f"{w}:{i}:{j}" for j in range(3));anchors.update({id:self.vector(word) for id,word in zip(ids,words)})
            dest=ids
            for action in path:dest=tuple(dest[j] for j in PERMS[action])
            event=f"{w}:e{i}"
            before.append(RoleBinding(event,w,self.frame.schema.roles,ids))
            after.append(RoleBinding(event,w,self.frame.schema.roles,dest))
            sentences.append(f"The {words[0]} {words[1]} the {words[2]}.")
        store=AnchorStore(w,anchors)
        return self.frame.measure(store,before),self.frame.measure(store,after),sentences


def language_run(seed):
    g=LanguageWindows(seed);f=g.frame;m=OperatorMemory(f)
    fits=[];trained_words=set();tests=set()
    for action in PERMS:
        worlds=[]
        for _ in range(FIT+SELECT+CAL):
            x,y,s=g.world((action,),48)
            trained_words.update(s);worlds.append((x,y))
        r=m.fit(action,worlds[:FIT],worlds[FIT:FIT+SELECT],worlds[-CAL:]);assert r["accepted"],r
        fits.append(r)
    blob,h=m.checkpoint();cp={"trained":blob};replica=restore(blob,expected_digest=h,frame_id=f.id)
    rows=[];rng=np.random.default_rng(seed+99)
    for i in range(36):
        # Ordered, previously untrained sequences. Noncommutative order
        # control deliberately reverses the announced list.
        path=("swap_02","swap_01") if i%3==0 else ("swap_01","swap_02","swap_01","swap_02") if i%3==1 else ("swap_02","swap_01","swap_02")
        x,y,s=g.world(path,24,holdout=True);tests.update(s)
        t=m.issue(x,path);z=replica.issue(x,path)
        assert np.array_equal(t.prediction,z.prediction)
        r=m.observe(t,y);assert r==replica.observe(z,y)
        keys=tuple(m.actions[a][-1] for a in reversed(path))
        wrong,_,_,_=m._roll(x.values,keys)
        wrong_loss=float(np.mean((wrong-y.values)**2)) if wrong is not None else None
        bad,_,_,_=m._roll(x.values[:,[2,1,0]],tuple(m.actions[a][-1] for a in path))
        rows.append(dict(path=path,examples=s[:3],correct=r,wrong_order_loss=wrong_loss,
                         order_changed=path!=tuple(reversed(path)),misbinding_loss=float(np.mean((bad-y.values)**2))))
    assert not trained_words&tests
    cp["final"]=m.checkpoint()[0];assert replica.checkpoint()[0]==cp["final"]
    wrong=[r["wrong_order_loss"] for r in rows if r["wrong_order_loss"] is not None and r["order_changed"]]
    overlap=len(set(sum(TRAIN,()))&set(sum(TEST,())))
    return dict(seed=seed,worlds=len(rows),events=len(rows)*24,train_unique_sentences=len(trained_words),
                test_unique_sentences=len(tests),lexical_overlap=overlap,fit=fits,summary=metrics(rows,"correct"),
                changed_order_worlds=len(wrong),reversed_order_mse=float(np.mean(wrong)),
                misbinding_mse=float(np.mean([r["misbinding_loss"] for r in rows])),records=rows),cp


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--checkpoint-dir")
    p.add_argument("--pilot",action="store_true");p.add_argument("--section",choices=("all","recurrent","source","language"),default="all");a=p.parse_args()
    result=dict(schema="rfc18-operators-v1",recurrent=[],source=[],language=[])
    def add(kind,seed,run):
        r,cp=run(seed);print(kind,seed,json.dumps({k:v for k,v in r.items() if k!="records"},indent=2),flush=True)
        if a.checkpoint_dir:
            d=Path(a.checkpoint_dir);d.mkdir(exist_ok=True,parents=True)
            for k,v in cp.items():(d/f"{kind}-{seed}-{k}.json").write_bytes(v)
        result[kind].append(r)
    for kind,seeds,fn in (("recurrent",(1801,) if a.pilot else SEEDS,recurrent_run),
                          ("source",(1807,) if a.pilot else (1951,1973),source_run),
                          ("language",(1809,) if a.pilot else (1979,1987),language_run)):
        if a.section in ("all",kind):
            for seed in seeds:add(kind,seed,fn)
    Path(a.out).write_text(json.dumps(result,indent=2,allow_nan=False))
    if not a.pilot:
        for t in result["recurrent"]:
            a=t["summary"]["mixture"];d=t["summary"]["dense_mix"]
            assert a["directions"]<a["operators"] and a["fit_coefficients"]<d["fit_coefficients"]
            assert a["mixture_worlds"]>0 and t["noncommutative_mse"]>1e-8 and t["restores"]>0
            # Pin the measured final independent-seed quality as a
            # reproducible regression gate (not an a priori significance test).
            assert a["mse"]<min(a["persistence"],t["summary"]["contextual"]["mse"])
            assert a["base_macs"]+a["shadow_macs"]+a["mix_macs"]<d["base_macs"]+d["shadow_macs"]+d["mix_macs"]
        for t in result["source"]:
            assert t["readout"]["max_difference"]<2e-12 and t["source_preserved"] and t["summary"]["adaptive"]["mse"]<t["summary"]["adaptive"]["persistence"]
        for t in result["language"]:
            assert t["lexical_overlap"]==0 and t["summary"]["mse"]<1e-8 and t["reversed_order_mse"]>1e-4
