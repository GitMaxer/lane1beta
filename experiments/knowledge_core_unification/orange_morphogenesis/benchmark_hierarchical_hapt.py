"""M56 hierarchical unlabelled HAPT domain discovery, then numeric BPE cue association
from separately observed paired examples. Actual action labels ONLY used
to generate the authored stimulus and score physical cluster semantics.
No action IDs in cluster FIT/CAL or numeric router. No autonomous speech claim.
"""
from pathlib import Path
import argparse,json
import numpy as np
from .benchmark_hapt_effects import load,HAPT_SHA,PHRASES,OOD,vector
from .benchmark_sensor_state_geometry import feature as state_feature
from .benchmark_scope_operator import Native,ASSETS,NAMES
from .benchmark_bpe_geometry_acquisition import feature
from .local_dendritic_intervention import unit
from .latent_physical_domains import discover,nearest,ari
from .hierarchical_physical_domains import refine,leaf

def run(seed,events,users,n):
    rng=np.random.default_rng(seed);u=list(rng.permutation(users));parts={'gf':u[:8],'gc':u[8:14],'refcal':u[14:18],'lf':u[18:21],'lc':u[21:24],'held':u[24:]}
    cache={}
    for s in u:
        for a,w in PHRASES.items():
            r=events[s,a];b=r['before'];q=r['after'];t=r['motion']
            g0=state_feature(b,'gravity_dynamic');g1=state_feature(q,'gravity_dynamic');d=np.asarray(vector(t,b,256,'relative_motion'))-np.asarray(vector(b,b,256,'relative_motion'))
            delta=np.asarray(vector(q,b,256,'boundary_state'))-np.asarray(vector(b,b,256,'boundary_state'))
            cache[s,a]=(dict(gravity=np.r_[g0,g1],delta=delta,motion=d,joint=np.r_[g0,g1,unit(d)]),g0)
    def rows(part):
        z=[(int(s),a) for s in parts[part] for a in PHRASES];rng.shuffle(z);return z
    rs={p:rows(p) for p in parts};views=lambda p:{name:np.stack([cache[s,a][0][name] for s,a in rs[p]]) for name in ('gravity','delta','motion','joint')}
    model,search=discover(views('gf'),views('gc'),seed);score,view,k,centers,center,scale,sil,st=model
    def parent(s,a):return int(nearest(((cache[s,a][0][view]-center)/scale)[None,:],centers)[0])
    models,details=refine(views('gf'),views('refcal'),[parent(s,a) for s,a in rs['gf']],[parent(s,a) for s,a in rs['refcal']],seed)
    leaves=[(i,j) for i in range(k) for j in range(models[i][2] if i in models else 1)];leaf_ids={l:i for i,l in enumerate(leaves)}
    def domain(s,a):return leaf_ids[leaf(parent(s,a),cache[s,a][0],models)]
    held_labels=[a for s,a in rs['held']];held_clusters=[domain(s,a) for s,a in rs['held']];gc_labels=[a for s,a in rs['gc']];gc_clusters=[domain(s,a) for s,a in rs['gc']]
    root_held=[parent(s,a) for s,a in rs['held']];root_cal=[parent(s,a) for s,a in rs['gc']];root_map={i:max(PHRASES,key=lambda a:sum(x==i and y==a for x,y in zip(root_cal,gc_labels))) for i in range(k)}
    root_semantic=sum(root_map[d]==a for a,d in zip(held_labels,root_held));root_ari=ari(root_held,held_labels);root_k=k;k=len(leaves)
    # Map to action only for selectivity audit; not used by inference.
    cluster_to_action={i:max(PHRASES,key=lambda a:sum(x==i and y==a for x,y in zip(gc_clusters,gc_labels))) for i in range(k)}
    semantic=sum(cluster_to_action[d]==a for a,d in zip(held_labels,held_clusters))
    names=[x for x in dict.fromkeys(NAMES.split()) if len(n.ids(x))==1];names=list(rng.permutation(names));pools={s:names[i*30:(i+1)*30] for i,s in enumerate(('lf','lc','held'))};cues={}
    def cue(words,part):
        key=tuple(n.ids(words))
        if key not in cues:cues[key]=np.asarray(feature(n.views(key),'position_map'))
        a,b=rng.choice(pools[part],size=2,replace=False);nu=np.asarray(feature(n.views(n.ids(a)+n.ids(b)),'position_map'))
        return unit(cues[key]+.25*nu)
    co={}
    for part in ('lf','lc','held'):
        co[part]=[(cue(PHRASES[a],part),cache[s,a][1],domain(s,a),a) for s,a in rs[part]]
    negatives=[(cue(w,'lc'),co['lc'][i%len(co['lc'])][1],None,None) for i,w in enumerate(OOD[::2])]
    heldneg=[(cue(w,'held'),co['held'][i%len(co['held'])][1],None,None) for i,w in enumerate(OOD[1::2])]
    stats={}
    for method in ('cue','state','joint'):
        # No class/action identity in features or targets: only inferred
        # physical cluster index learned before lexical observation.
        def x(r):
            c,b,_,_=r
            if method=='cue':return c
            if method=='state':return unit(b)
            return np.r_[c,unit(b)]/np.sqrt(2)
        train=co['lf'];valid=sorted(set(r[2] for r in train));proto=np.stack([np.mean([x(r) for r in train if r[2]==d],axis=0) for d in valid]);proto=np.stack([unit(q) for q in proto])
        def pred(r):
            s=proto@unit(x(r));ix=np.argsort(s)[::-1];return valid[int(ix[0])],float(s[ix[0]]-s[ix[1]]) if len(ix)>1 else 0.,float(s[ix[0]])
        # Independent paired CAL plus unknown negative stimuli; threshold
        # uses top similarity and gap, selected fixed grid for zero false.
        cal=co['lc']+negatives;raw=[(pred(r),r[2]) for r in cal];candidates=[]
        for margin in np.r_[0.,[np.nextafter(v[0][1],np.inf) for v in raw]]:
            for sim in np.r_[-1.,[np.nextafter(v[0][2],np.inf) for v in raw]]:
                ok=sum(p==y and m>=margin and s>=sim for (p,m,s),y in raw);bad=sum(p!=y and m>=margin and s>=sim for (p,m,s),y in raw)
                if bad==0:candidates.append((ok,-float(margin),-float(sim)))
        _,mn,sn=max(candidates);margin,sim=-mn,-sn;good=wrong=refused=false=0;transfer=0
        for r in co['held']:
            p,m,s=pred(r)
            if m<margin or s<sim:refused+=1
            elif p==r[2]:good+=1;transfer+=int(cluster_to_action[p]==r[3])
            else:wrong+=1
        for r in heldneg:
            p,m,s=pred(r);false+=int(m>=margin and s>=sim)
        stats[method]=dict(good=good,wrong=wrong,refused=refused,ood_accept=false,ood=len(heldneg),semantic_correct=transfer,ungated_correct=sum(pred(r)[0]==r[2] for r in co['held']))
    assert n.initial==n.pins();return dict(seed=seed,subjects={k:list(map(int,v)) for k,v in parts.items()},selected_view=view,domains=k,root_domains=root_k,root_ari=root_ari,root_semantic=root_semantic,refinements=details,unsupervised_score=score,silhouette=sil,stability=st,search=search,held_semantic_correct=semantic,held_ari=ari(held_clusters,held_labels),held=len(held_labels),routing=stats)
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args();events,users=load(a.assets/'hapt'/'hapt.zip');rows=[]
    for seed in (56101,56111,56121,56131,56141,56151,56161,56171):
        n=Native(a.assets,seed);r=run(seed,events,users,n);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='raw HAPT unlabelled coarse-to-local child domain refinement, separate refinement CAL, paired authored BPE cue, held semantic audit',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
