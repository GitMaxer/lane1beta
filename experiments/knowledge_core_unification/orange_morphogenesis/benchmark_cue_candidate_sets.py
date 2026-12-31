"""M130 ambiguity-aware grounded cue candidate sets, no forced semantics.
Observed FIT cue cooccurrence counts over independently discovered
physical clusters; no fabricated evidence. Authored CAL unsupported
phrases determine support gate; fixed top-k set sizes 1,2,4 are a
risk/coverage frontier, no HELD selection. A set is NOT a free answer.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .wisdm_sensor_geometry import PHRASES,WISDM_SHA
from .benchmark_wisdm_physical_views import read_cache
from .paired_physical_embedding import fit_embedding,choose_clusters,nearest
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_bpe_geometry_acquisition import feature
from .benchmark_paired_cue_grounding import FORMS,CAL_BAD,HELD_BAD

def run(seed,cache,users,n):
    rng=np.random.default_rng(seed);u=list(map(int,rng.permutation(users)));parts={'fit':u[:16],'cal':u[16:27],'held':u[27:]}
    def pack(part):
        rows=[(p,a) for p in parts[part] for a in PHRASES];rng.shuffle(rows);x,y=(np.stack([cache[p,a]['signature'][w] for p,a in rows]) for w in (0,1))
        return rows,x,y,np.asarray([p for p,a in rows])
    f,fx,fy,gf=pack('fit');c,cx,cy,gc=pack('cal');h,hx,hy,gh=pack('held')
    physical=fit_embedding(fx,fy,gf,'pair',seed=seed);_,d,k,centers,_,_=choose_clusters(physical,fx,fy,cx,cy,gc,seed)
    data={}
    for part,rows,x,y in (('fit',f,fx,fy),('cal',c,cx,cy),('held',h,hx,hy)):
        a=nearest(physical.transform(x,d),centers);b=nearest(physical.transform(y,d),centers)
        data[part]=[(code,int(a[i]),bool(a[i]==b[i])) for i,(p,code) in enumerate(rows)]
    phrases=sorted(set(x for v in FORMS.values() for x in v)|set(CAL_BAD)|set(HELD_BAD));features={};tokens={}
    for p in phrases:
        ids=tuple(n.ids(p));tokens[p]=set(ids);features[p]=np.asarray(feature(n.views(ids),'position_map'))
    support={}
    for code,z,stable in data['fit']:
        if stable:
            for p in FORMS[code][:3]:
                support.setdefault(p,np.zeros(k,float))[z]+=1.
    unique=sorted(support);counts=np.stack([support[p] for p in unique]);P=np.stack([features[p] for p in unique])
    def scores(p,mode):
        if mode=='cosine':return P@features[p]
        return np.asarray([len(tokens[p]&tokens[q])/max(len(tokens[p]|tokens[q]),1) for q in unique])
    def distribution(p,mode,temp):
        sim=scores(p,mode);m=float(sim.max());w=np.exp((sim-m)/temp);v=w@counts
        return v/v.sum(),m
    results={}
    for mode in ('token','cosine'):
        gate=float(np.nextafter(max(scores(p,mode).max() for p in CAL_BAD),np.inf))
        cal=[(p,z,stable) for code,z,stable in data['cal'] for p in FORMS[code][3:5]]
        opts=[]
        for temp in (.02,.05,.1,.2):
            vals=[-np.log(max(distribution(p,mode,temp)[0][z],1e-12)) for p,z,stable in cal if stable and scores(p,mode).max()>=gate]
            if vals:opts.append((float(np.mean(vals)),temp,len(vals)))
        temp=min(opts)[1] if opts else .05
        out={}
        for size in (1,2,4):
            def evaluate(rows,form_indices):
                counts0=dict(total=0,stable=0,accepted=0,covered=0,wrong=0,ambiguous=0,refused=0,domain_entries=0)
                for code,z,stable in rows:
                    for ix in form_indices:
                        p=FORMS[code][ix];v,m=distribution(p,mode,temp);counts0['total']+=1;counts0['stable']+=int(stable)
                        if m<gate:counts0['refused']+=1;continue
                        selected=[int(i) for i in np.argsort(v)[::-1][:size] if v[i]>0.]
                        if not selected:counts0['refused']+=1;continue
                        counts0['accepted']+=1;counts0['domain_entries']+=len(selected)
                        if not stable:counts0['ambiguous']+=1
                        elif z in selected:counts0['covered']+=1
                        else:counts0['wrong']+=1
                return counts0
            out[str(size)]=dict(cal=evaluate(data['cal'],[3,4]),seen=evaluate(data['held'],[0]),anchor=evaluate(data['held'],[5]),synonym=evaluate(data['held'],[6]))
        false=sum(distribution(p,mode,temp)[1]>=gate for p in HELD_BAD)
        results[mode]=dict(support_gate=gate,temperature=temp,cal_support_count=next((v[2] for v in opts if v[1]==temp),0),held_unsupported_accept=int(false),held_unsupported=len(HELD_BAD),frontier=out)
    return dict(seed=seed,dim=d,k=k,participants={k:len(v) for k,v in parts.items()},stable_pairs={p:sum(v[2] for v in z) for p,z in data.items()},results=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();cache,users=read_cache(a.assets/'wisdm'/'views.npz');out=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed in (124101,124111,124121):
        if any(v['seed']==seed for v in out):continue
        z=run(seed,cache,users,Native(a.assets,seed));out.append(z);print(z,flush=True)
        a.out.write_text(json.dumps(dict(scope='set-valued observed cue cooccurrence retrieval, independent support CAL, fixed risk/coverage frontier, uncertain physical domains not speech answers',source='https://doi.org/10.24432/C5HK59',archive_sha=WISDM_SHA,panels=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
