"""M131/M133 source-pair cue ledger and prepared candidate parity.
Unlabelled geometry FIT/CAL, independently observed SUPPORT and HELD
WISDM pairs. Authored cue cooccurrence attached only to admitted support
sources. Quantify set coverage and refusal, exact prepared requalification,
real source revocation and stale candidate refusal. No free speech.
"""
import argparse,json,time
from pathlib import Path
from hashlib import sha256
import numpy as np
from .wisdm_sensor_geometry import PHRASES,WISDM_SHA
from .benchmark_wisdm_physical_views import read_cache
from .paired_physical_embedding import fit_embedding,choose_clusters
from .physical_domain_inventory import build_geometry,empty,add,revoke
from .prepared_physical_domains import DomainAuthority
from .cue_domain_ledger import empty as empty_ledger,attach,refresh,query,requalify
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
        if out is not None:o=out;admitted.append((source,code))
    op=o.digest();kw=dict(expected_geometry=gp,expected_owner=op)
    phrases=sorted(set(x for v in FORMS.values() for x in v)|set(CAL_BAD)|set(HELD_BAD));features={p:np.asarray(feature(n.views(tuple(n.ids(p))),'position_map')) for p in phrases}
    l=empty_ledger(geom,o,**kw)
    for i,(source,code) in enumerate(admitted):
        p=FORMS[code][i%3];l=attach(geom,o,l,source,features[p],**kw,expected_ledger=l.digest())
    lk=dict(**kw,expected_ledger=l.digest())
    auth=CueAuthority(geom,o,l,**lk);pin=auth.pin();phys=DomainAuthority(geom,o,**kw);pp=phys.pin()
    # Cooccurrence CAL unsupported phrasing calibrates numeric support.
    full=dict(min_support=-1.,temp=.05,max_candidates=3)
    vals=[auth.query(features[p],expected_pin=pin,**full) for p in CAL_BAD];tops=[z.support for z in vals if z is not None]
    gate=max(-1.,float(np.nextafter(max(tops),np.inf))) if tops else 1.
    gate=min(gate,1.);policy=dict(min_support=gate,temp=.05,max_candidates=3)
    # Exact canonical comparison and timings for all held distinct cue forms.
    pairs={};slow=[];fast=[];refs=[]
    for code in PHRASES:
        for i in (0,5,6):
            p=FORMS[code][i]
            now=time.perf_counter();q=query(geom,o,l,features[p],**lk,**policy);slow.append(time.perf_counter()-now)
            now=time.perf_counter();r0=auth.query(features[p],expected_pin=pin,**policy);fast.append(time.perf_counter()-now)
            assert q==r0;pairs[p]=q
            if q is not None:assert auth.requalify(q,features[p],expected_pin=pin,expected_candidate=q.digest(),**policy)==q.candidates;refs.append((p,q))
    results={}
    for name,i in (('seen',0),('anchor',5),('synonym',6)):
        total=accepted=covered=wrong=ambiguous=0
        for code,x0,y0 in zip(hc,h,j):
            total+=1;q=pairs[FORMS[code][i]]
            if q is None:continue
            accepted+=1;actual=phys.admit(x0,y0,expected_pin=pp)
            if actual is None:ambiguous+=1
            elif actual.domain in {v[0] for v in q.candidates}:covered+=1
            else:wrong+=1
        results[name]=dict(total=total,accepted=accepted,covered=covered,wrong=wrong,physical_unqualified=ambiguous)
    false=sum(auth.query(features[p],expected_pin=pin,**policy) is not None for p in HELD_BAD)
    # Revoke one actual witnessed lexical source. All old generation
    # candidates fail requalification; new canonical candidate set exact.
    source=admitted[0][0];rev=revoke(geom,o,source,**kw);newl=refresh(geom,o,rev,l,expected_geometry=gp,expected_old=op,expected_new=rev.digest(),expected_ledger=l.digest());nk=dict(expected_geometry=gp,expected_owner=rev.digest(),expected_ledger=newl.digest());p1=auth.revoke(source,expected_pin=pin)
    assert p1.inventory==nk['expected_owner'] and p1.ledger==nk['expected_ledger']
    stale=sum(auth.requalify(q,features[p],expected_pin=pin,expected_candidate=q.digest(),**policy) is None for p,q in refs)
    new_exact=sum(query(geom,rev,newl,features[p],**nk,**policy)==auth.query(features[p],expected_pin=p1,**policy) for p in pairs)
    assert n.initial==n.pins();return dict(seed=seed,dim=d,k=k,support_sources=len(admitted),ledger_rows=len(l.rows),gate=gate,query_exact=len(pairs),prepared_speedup=float(np.median(slow)/np.median(fast)),requal_exact=len(refs),stale_rejected=stale,removed_associations=len(l.rows)-len(newl.rows),new_exact=new_exact,held_unsupported_accept=int(false),held_unsupported=len(HELD_BAD),results=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();cache,users=read_cache(a.assets/'wisdm'/'views.npz');out=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed in (128101,128111,128121):
        if any(v['seed']==seed for v in out):continue
        z=run(seed,cache,users,Native(a.assets,seed));out.append(z);print(z,flush=True)
        a.out.write_text(json.dumps(dict(scope='current witnessed physical domain cue ledger, bounded source-proof candidates, prepared authority parity and actual support revocation',source='https://doi.org/10.24432/C5HK59',archive_sha=WISDM_SHA,assets=ASSETS,panels=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
