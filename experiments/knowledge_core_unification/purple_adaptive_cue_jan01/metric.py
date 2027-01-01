"""Adaptive candidate-only scoring. Independent reference metadata is never evidence."""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode,require
from ..purple_hkb_delta_issuance_jan01.directory import records
from ..purple_compact_sole_jan01.gate import CompactIssued
from ..purple_compact_walsh_jan01.session import WalshSession
from ..purple_compact_relational_cue_jan01.metric import scores,vector,huber,PARAMS
from .world import SensorCue
EPS=2e-8
MODES=('absolute','relative','blend','crossfit','corrected','consensus','adaptive','reference_adaptive')
WEIGHT=np.array((.5,.25,.25,.25))
def loss(a):return float(np.mean(np.sum(huber(a)*WEIGHT,axis=1)))
def reference(q):
    r=q.references
    if type(r)is not tuple or not 0<=len(r)<=8:return (False,np.zeros(4),1.)
    if len(r)<3:return (False,np.zeros(4),1.)
    try:
        a=np.array(r,dtype=float);require(a.shape==(len(r),2,4) and np.isfinite(a).all() and np.all((0<=a)&(a<=1)) and np.allclose(a[:,:,1:].sum(axis=2),1.,atol=1e-8),'malformed reference')
        d=a[:,1]-a[:,0];center=np.median(d,axis=0);scatter=float(np.max(np.median(np.abs(d-center),axis=0)))
        return (scatter<=.055 and float(np.max(np.abs(center)))<=.5,center,scatter)
    except (ValueError,TypeError):return (False,np.zeros(4),1.)
def features(q,f):
    sc=scores(q.cue.field,f);require(sc is not None,'source mask')
    fields=dict(map(vector,f.rows));r=np.stack([z-fields[i]for i,z in map(vector,q.cue.field.rows)if i in fields]);n=len(r);pen=1-n/len(q.cue.field.rows)
    center=np.median(r,axis=0);residual=r-center
    e=np.median(r[::2],axis=0);o=np.median(r[1::2],axis=0)
    # Nuisance fitted on disjoint facets and checked on withheld facets.
    cross=(loss(r[::2]-o)*len(r[::2])+loss(r[1::2]-e)*len(r[1::2]))/n+pen
    co=float(np.sqrt(np.sum((e-o)**2*WEIGHT)))
    effect=float(np.sqrt(np.sum(center**2*WEIGHT)))
    valid,ref,scatter=reference(q);corrected=loss(r-ref)+pen
    residual_ref=float(np.sqrt(np.sum((center-ref)**2*WEIGHT)))
    return dict(absolute=sc['huber'],relative=sc['relative'],blend=sc['blend'],crossfit=cross,corrected=corrected,n=n,coverage=n/len(q.cue.field.rows),effect=effect,coherence=co,ref_valid=valid,ref_scatter=scatter,ref_residual=residual_ref)

@dataclass(frozen=True)
class Frame:
    status:str
    epoch:int
    generation:str
    root:str
    request:str
    rows:tuple=()
    execution_permitted:bool=field(default=False,init=False)

class Search:
    def __init__(self,x,cache=None):
        require(type(x)is CompactIssued and x.current(),'qualified sole issuance')
        self.x=x;self.cached=cache;self.wh=None if cache is None else WalshSession(x,cache)
    def batch(self,cues):
        x=self.x;require(type(cues)is tuple and 1<=len(cues)<=8 and all(type(q)is SensorCue for q in cues),'bounded cue')
        def res(q,status,rows=()):return Frame(status,x.epoch,x.generation,x.source_seal,sha256(encode([q.wire(),x.epoch,x.generation,x.source_seal])).hexdigest(),tuple(rows))
        if not x.current():return tuple(res(q,'stale')for q in cues)
        inv=records(x.root);sub=[]
        for q in cues:
            c=q.cue;role=x.gate.owner.roles.get(c.predicate)
            if role is None or (c.role,c.to)not in (role,role[::-1])or not c.field.rows:sub.append(());continue
            sub.append(tuple(sorted(k for k,(mask,_)in inv.items()if k[0]==c.scope and k[1]in c.contexts and k[2:5]==(c.time,c.predicate,c.role)and k[6]==c.to and (int(mask,16)&c.field.mask).bit_count()>=PARAMS['min_overlap']and (int(mask,16)&c.field.mask).bit_count()/len(c.field.rows)>=PARAMS['min_coverage'])))
        keys=tuple(sorted(set(k for l in sub for k in l)))
        if len(keys)>256:return tuple(res(q,'budget')for q in cues)
        # Exact source-qualified independent M decode; no measurement or
        # nuisance estimate may fill a missing source field.
        raw=(self.wh.read_batch(keys)if self.wh else x.read_batch(keys))if keys else ()
        if not x.current()or any(s!='recovered' or f is None for s,f in raw):return tuple(res(q,'interference')for q in cues)
        fields={k:f for k,(_,f)in zip(keys,raw,strict=True)}
        out=tuple(res(q,'candidates'if s else'unknown',tuple((k,features(q,fields[k]),inv[k][1])for k in s))for q,s in zip(cues,sub,strict=True))
        return out if x.current()else tuple(res(q,'stale')for q in cues)

def rank(rows,mode):
    return sorted(((f[mode],k,f)for k,f,_ in rows),key=lambda x:(x[0],x[1]))
def best(rows,mode,mx,mg):
    r=rank(rows,mode)
    if not r:return None
    s,k,f=r[0];gap=r[1][0]-s if len(r)>1 else float('inf')
    return (k,f)if s+EPS<mx and gap>mg+EPS else None
def decide(rows,mode,p):
    """Output candidate only (or refusal); no memory or factual writes."""
    if not rows:return None,'empty'
    mx,mg=p['maximum'],p['margin']
    if mode in ('absolute','relative','blend','crossfit','corrected'):
        q=best(rows,mode,mx,mg)
        if mode=='corrected'and(q is None or not q[1]['ref_valid']):q=None
        return (q[0],'fixed')if q else(None,'threshold')
    a=best(rows,'absolute',mx,mg);r=best(rows,'relative',mx,mg);cross=best(rows,'crossfit',mx,mg);c=best(rows,'corrected',mx,mg)
    if mode=='consensus':
        return (a[0],'consensus')if a and r and a[0]==r[0]else(None,'disagree')
    if mode=='reference_adaptive'and c and c[1]['ref_valid']and c[1]['ref_residual']<p['coherence']-EPS:
        # Independent nuisance measurement can disambiguate exact relative
        # collisions, but is untrusted metadata. Require independent raw or
        # relative agreement, unless reference itself corroborates residual.
        if (a and a[0]==c[0])or (r and r[0]==c[0])or(c[1]['n']>=p['min_n'] and c[1]['ref_scatter']<p['reference_scatter']-EPS and c[1]['ref_residual']<p['coherence']*.6-EPS):
            return c[0],'reference'
    # Strong absolute when relative rejects on sparse evidence: only accept
    # if relative best is same and no competitor near it.
    if a and (r and a[0]==r[0] or(a[1]['n']<=p['partial_n'] and rank(rows,'relative')[0][1]==a[0] and(len(rows)==1 or rank(rows,'relative')[1][0]-rank(rows,'relative')[0][0]>p['alias_margin']+EPS))):
        return a[0],'absolute'
    if r and cross and r[0]==cross[0]:
        f=r[1]
        if f['n']>=p['min_n'] and f['effect']>p['min_effect']+EPS and f['coherence']<p['coherence']-EPS and f['coverage']>=.9:
            if mode=='reference_adaptive'and f['ref_valid']and f['ref_residual']>=p['coherence']-EPS:return None,'reference_disagree'
            if a and a[0]!=r[0]:return None,'absolute_disagree'
            return r[0],'crossfit_nuisance'
    return None,'uncertainty'
