"""A38 current observed context geometry revisions on real source types."""
from pathlib import Path
import argparse,json
from hashlib import sha256
import numpy as np
from sklearn.cluster import KMeans
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from .benchmark_blue_hmt_roles import ASSETS,UD,verify
from .benchmark_context_geometry import TRAIN,sentences,counts
from .factor_context_chart import ContextChart
from .source_categories import SourceCategories,ObservedGeometry
from .adaptive_categories import unit

def chart_pin(c):
    h=sha256(c.left_mask.tobytes())
    for z in c.factors:h.update(z.marginal.tobytes());h.update(z.basis.tobytes())
    for a in (c.collapse.data,c.collapse.indices,c.collapse.indptr):h.update(a.tobytes())
    return h.hexdigest()

def observation(src,part,t,X,frame,c):
    x=X[t];h=sha256(f"{src}|{part}|{t}|{c}".encode());h.update(x.indices.tobytes());h.update(x.data.tobytes())
    return ObservedGeometry(f"{src}:{part}:{t}",h.hexdigest(),c,frame.values[t])

def run(seed,assets):
    rng=np.random.default_rng(seed);vp=assets/"data/gpt2/vocab.json";mp=assets/"data/gpt2/merges.txt";verify(vp,ASSETS["vocab.json"]);verify(mp,ASSETS["merges.txt"])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);v=enc.vocab_size
    fit=sentences(assets/"ud-ewt/en_ewt-ud-train.conllu",TRAIN,enc);X,F=counts(fit,v);eligible=np.flatnonzero(np.asarray(X.sum(1)).ravel()>=8)
    unseen=rng.choice(eligible,size=len(eligible)//4,replace=False);known=np.setdiff1d(eligible,unseen);chart=ContextChart.fit(X[known],F,v,seed=seed);cp=chart_pin(chart)
    ref=chart.encode(X);valid=known[ref.observed[0][known]&ref.observed[1][known]&ref.observed[2][known]];old=unit(ref.values[valid])
    anchors=unit(KMeans(n_clusters=32,n_init=3,random_state=seed).fit(old).cluster_centers_)
    threshold=float(np.quantile(np.max(old@anchors.T,axis=1),.1));out={}
    for src,sha in UD.items():
        ss=sentences(assets/f"ud-{src}"/f"en_{src}-ud-test.conllu",sha,enc)
        A,_=counts(ss[:len(ss)//2],v,F);B,_=counts(ss[len(ss)//2:],v,F)
        a,b=chart.encode(A),chart.encode(B);ok=(a.mass[0]>=2)&(a.mass[1]>=2)&(b.mass[0]>=2)&(b.mass[1]>=2)
        for mask in a.observed+b.observed:ok&=mask
        ids=unseen[ok[unseen]];ids=rng.permutation(ids)[:64];owner=SourceCategories(cp,anchors,threshold,64)
        leases={};oldobs={}
        for t in ids:
            t=int(t);o=observation(src,"first",t,A,a,cp);leases[t]=owner.register(str(t),o);oldobs[t]=o
        assert owner.verify()
        before=owner.centers();changed=stale=refused=protected=0
        for t in ids[::2]:
            t=int(t);l=leases[t];oldc=owner.centers();p=observation(src,"second",t,B,b,cp)
            n=owner.revise(l,p);newc=owner.centers();leases[t]=n;changed+=int(n.category!=l.category)
            # Other centers must remain exactly unchanged; only the two
            # old/new affected categories can be altered or removed.
            for k in set(oldc)&set(newc)-{l.category,n.category}:
                assert np.array_equal(oldc[k],newc[k]);protected+=64
            try:owner.read(l)
            except ValueError:stale+=1
            else:raise AssertionError("stale observed type")
            try:owner.revise(n,oldobs[t])
            except ValueError:refused+=1
            else:raise AssertionError("retired witness")
            assert owner.verify()
        unrelated=0
        for t in ids[1::2]:
            t=int(t);assert np.array_equal(owner.read(leases[t]),oldobs[t].vector);unrelated+=64
        out[src]=dict(observed=len(ids),revisions=len(ids[::2]),category_changed=changed,stale_rejections=stale,retired_witness_rejections=refused,protected_center_coordinates=protected,unrelated_coordinates=unrelated,
            initial_categories=len(before),final_categories=len(owner.centers()),old_anchors_exact=all(np.array_equal(before[k],owner.centers()[k])for k in range(32)))
    return dict(seed=seed,fit_known=len(known),threshold=threshold,results=out)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rows=[]
    for seed in (10101,10102,10103):
        q=run(seed,a.assets);rows.append(q);print(q,flush=True)
        Path(__file__).with_name("A38_RESULTS.json").write_text(json.dumps(dict(scope="real independent context observations, geometric category revisions, no POS labels or semantic authority",rows=rows,complete=len(rows)==3),indent=2,sort_keys=True)+"\n")
