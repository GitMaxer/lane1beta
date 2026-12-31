"""M141 few-shot observed new-cue acquisition, not unseen semantics.
Discovered physical domains with current witnessed support. Novel authored
cue becomes known only when cooccurring with actual independent SUPPORT
record observed; matched vs mispaired controls. Dose 0/1/2/4 independent
source participants per activity recording, held physical evidence separate.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from .wisdm_sensor_geometry import PHRASES,WISDM_SHA
from .benchmark_wisdm_physical_views import read_cache
from .paired_physical_embedding import fit_embedding,choose_clusters
from .physical_domain_inventory import build_geometry,empty,add
from .prepared_physical_domains import DomainAuthority
from .cue_domain_ledger import empty as empty_ledger,attach
from .prepared_cue_domain_ledger import CueAuthority
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_bpe_geometry_acquisition import feature
from .benchmark_paired_cue_grounding import FORMS,CAL_BAD,HELD_BAD

def run(seed,cache,users,n):
    rng=np.random.default_rng(seed);u=list(map(int,rng.permutation(users)));parts={'fit':u[:16],'cal':u[16:26],'support':u[26:34],'held':u[34:]}
    def pack(part):
        rows=[(p,a) for p in parts[part] for a in PHRASES];rng.shuffle(rows);x,y=(np.stack([cache[p,a]['signature'][w] for p,a in rows]) for w in (0,1))
        return x,y,[sha256(f'{WISDM_SHA}:{p}:{a}:paired-window'.encode()).hexdigest() for p,a in rows],[str(p) for p,a in rows],[a for p,a in rows]
    x,y,fs,fg,_=pack('fit');a,b,cs,cg,_=pack('cal');s,t,ss,sg,sc=pack('support');h,j,hs,hg,hc=pack('held')
    model=fit_embedding(x,y,fg,'pair',seed=seed);_,d,k,c,_,_=choose_clusters(model,x,y,a,b,cg,seed)
    geom=build_geometry(WISDM_SHA,fs,fg,model,d,c,zip(cs,cg,a,b));gp=geom.digest();o=empty(geom,gp);admitted=[]
    for source,participant,x0,y0,code in zip(ss,sg,s,t,sc):
        out=add(geom,o,source,participant,x0,y0,expected_geometry=gp,expected_owner=o.digest())
        if out is not None:o=out;admitted.append((source,participant,code))
    op=o.digest();kw=dict(expected_geometry=gp,expected_owner=op)
    phrases=sorted(set(x for v in FORMS.values() for x in v)|set(CAL_BAD)|set(HELD_BAD));features={p:np.asarray(feature(n.views(tuple(n.ids(p))),'position_map')) for p in phrases}
    l=empty_ledger(geom,o,**kw);base_people=set(map(str,parts['support'][:4]));new_people=set(map(str,parts['support'][4:]))
    oldrows=[];newrows={c:[] for c in PHRASES}
    for i,(source,participant,code) in enumerate(admitted):
        if participant in base_people:
            p=FORMS[code][i%3];l=attach(geom,o,l,source,features[p],**kw,expected_ledger=l.digest());oldrows.append(source)
        elif participant in new_people:newrows[code].append((source,participant))
    for code in newrows:newrows[code].sort(key=lambda row:row[1])
    da=DomainAuthority(geom,o,**kw);dp=da.pin();truth=[da.admit(x0,y0,expected_pin=dp) for x0,y0 in zip(h,j)];codes=list(PHRASES);wrong_code={c:codes[(i+7)%len(codes)] for i,c in enumerate(codes)}
    results={}
    for mode in ('matched','mispaired'):
        ledger=l;points=[];seen=set()
        for dose in (0,1,2,4):
            added=0
            for code,rr in newrows.items():
                target=code if mode=='matched' else wrong_code[code]
                for source,pid in rr[:dose]:
                    if source in seen:continue
                    ledger=attach(geom,o,ledger,source,features[FORMS[target][6]],**kw,expected_ledger=ledger.digest());seen.add(source);added+=1
            auth=CueAuthority(geom,o,ledger,**kw,expected_ledger=ledger.digest());pin=auth.pin();full=dict(min_support=-1.,temp=.05,max_candidates=3)
            vals=[auth.query(features[p],expected_pin=pin,**full) for p in CAL_BAD];tops=[z.support for z in vals if z is not None];gate=min(1.,float(np.nextafter(max(tops),np.inf))) if tops else 1.;policy=dict(min_support=gate,temp=.05,max_candidates=3)
            metrics={}
            for name,ix in (('old_seen',0),('new_observed_form',6),('untrained_anchor',5)):
                accepted=covered=wrong=unqualified=0
                for code,actual in zip(hc,truth):
                    q=auth.query(features[FORMS[code][ix]],expected_pin=pin,**policy)
                    if q is None:continue
                    accepted+=1
                    if actual is None:unqualified+=1
                    elif actual.domain in {v[0] for v in q.candidates}:covered+=1
                    else:wrong+=1
                metrics[name]=dict(total=len(h),accepted=accepted,covered=covered,wrong=wrong,physical_unqualified=unqualified)
            assert all(v in ledger.rows for v in l.rows)
            points.append(dict(dose=dose,added=added,total_new=len(seen),ledger_rows=len(ledger.rows),held_unsupported_accept=sum(auth.query(features[p],expected_pin=pin,**policy) is not None for p in HELD_BAD),metrics=metrics))
        results[mode]=points
    return dict(seed=seed,k=k,dim=d,support_total=len(admitted),old_associations=len(oldrows),new_support_available=sum(map(len,newrows.values())),physical_held_qualified=sum(z is not None for z in truth),results=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();cache,users=read_cache(a.assets/'wisdm'/'views.npz');out=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed in (128101,128111,128121):
        if any(v['seed']==seed for v in out):continue
        z=run(seed,cache,users,Native(a.assets,seed));out.append(z);print(z,flush=True)
        a.out.write_text(json.dumps(dict(scope='few-shot observed authored cue cooccurrence acquisition with real physical source, matched versus mispaired, held independent physical observation',source='https://doi.org/10.24432/C5HK59',archive_sha=WISDM_SHA,assets=ASSETS,panels=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
