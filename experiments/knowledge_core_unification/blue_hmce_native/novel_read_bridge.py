"""Prospective G12N source-only geometry bridge, two independent FIT/CAL contexts.
No teacher map or W/logit/response data. All actual FIT+CAL observations (even
unqualified pairs) enter the novelty exclusion ledger, never held.
"""
from dataclasses import dataclass
import hashlib,collections
import numpy as np
import g12_read_bridge as math_bridge
import g12_native_read_scope as ns
from novel_read_source import route,parse

FIXED_GAIN=.5;CAP=.25;CAL_MIN=.02;CAL_Q=.90;USE_Q=.985

def require(v,m):
    if not v:raise RuntimeError(m)
def fp(o):return math_bridge.sha(o.q),o.row,math_bridge.sha(o.read)
def raw_sha(o):return hashlib.sha256(o.raw).hexdigest()
def raw_hash(o):return raw_sha(o)

class CompletePhysicalNovelty(ns.PhysicalNovelty):
    """Strict superset of every observed FIT+CAL endpoint, including eventless,
    source-ambiguous or unstable anchor rows. They cannot leak novelty.
    """
    def __init__(self,pairs,all_endpoints):
        super().__init__(pairs);by=collections.defaultdict(list)
        for split,prior,current in all_endpoints:
            require(split in ('fit','cal')and prior.raw==current.raw and current.owner==self.owner,'actual all TRAIN source endpoints and exact current owner')
            by[split].append((prior,current))
        require(len(by['fit'])==len(by['cal'])==16 and len({a.owner for rs in by.values()for a,b in rs})==1,'complete prospective 16+16 FIT/CAL cohort from one prior and one current owner')
        raw={s:{raw_sha(b)for a,b in rs}for s,rs in by.items()};require(len(raw['fit'])==len(raw['cal'])==16 and not raw['fit']&raw['cal'],'exact raw FIT/CAL source disjoint')
        self.fingerprints=frozenset(fp(o)for rs in by.values()for a,b in rs for o in (a,b));self.reads=frozenset(x[2]for x in self.fingerprints);self.q_rows=frozenset((q,r)for q,r,h in self.fingerprints);self.train_raw=frozenset(raw['fit']|raw['cal']);self.digest=ns.full_hash(dict(owner=self.owner,rows=sorted(self.fingerprints),fit_sources=sorted(raw['fit']),cal_sources=sorted(raw['cal']),scope='all_observed_endpoints_including_unqualified'))
    def prior_novel(self,o):return bool(o.eventful and raw_sha(o)not in self.train_raw and fp(o)not in self.fingerprints and math_bridge.sha(o.read)not in self.reads)

@dataclass(frozen=True)
class Chart:
    key:tuple
    owner:str
    fit_raw_sha:tuple
    fit_anchors:tuple
    delta_u:np.ndarray
    delta_b:np.ndarray

def _readonly(x):
    z=x.copy();z.flags.writeable=False;return z

def pair_valid(a,b,authority_prior,authority_current):
    k=route(a.raw)
    return (a.raw==b.raw and authority_prior.owner==a.owner and authority_current.owner==b.owner and k is not None and a.eventful and b.eventful and a.row==b.row>=0 and np.array_equal(a.q,b.q)and authority_prior.admits(a.row,k)and authority_current.admits(b.row,k)and math_bridge.eligible(a.read)and math_bridge.eligible(b.read))

def fit_chart(pairs):
    require(len(pairs)==2,'two actual paired FIT examples per literal key');key=route(pairs[0].current.raw);owner=pairs[0].current.owner
    require(all(route(p.current.raw)==key and p.current.owner==owner and parse(p.current.raw).template in (0,1)for p in pairs),'same source role/ref/facet owner, FIT templates only')
    require(len({raw_sha(p.current)for p in pairs})==2 and len({math_bridge.sha(p.current.read)for p in pairs})==2 and len({math_bridge.sha(p.prior.read)for p in pairs})==2,'genuinely distinct physical FIT states pre+post')
    du=np.mean([math_bridge.unit(p.prior.read[:64])-math_bridge.unit(p.current.read[:64])for p in pairs],axis=0);db=np.mean([math_bridge.unit(p.prior.read[128:384])-math_bridge.unit(p.current.read[128:384])for p in pairs],axis=0)
    return Chart(key,owner,tuple(raw_sha(p.current)for p in pairs),tuple((p.current.row,_readonly(p.current.q))for p in pairs),_readonly(du),_readonly(db))

def proposals(ob,chart,charts,seed):
    x=ob.read
    if not ob.eventful or not math_bridge.eligible(x):return None,'native_event_or_block_unavailable'
    if ob.owner!=chart.owner or route(ob.raw)!=chart.key:return None,'owner_or_source_mismatch'
    u,au=math_bridge._move(x[:64],chart.delta_u);b,ab=math_bridge._move(x[128:384],chart.delta_b,positive=True);z=math_bridge._assemble(x,u,b)
    if z is None:return None,'invalid_candidate'
    rng=np.random.default_rng(math_bridge.seed_of(seed,ob.raw,b'G12N-angle-sham'));su=math_bridge._match_sham(x[:64],au,rng,False);sb=math_bridge._match_sham(x[128:384],ab,rng,True);sham=math_bridge._assemble(x,su,sb)
    if sham is None:return None,'matched_positive_angle_sham_unavailable'
    # stable key namespace, role, requested name, facet. Derange requested
    # name only, same role/facet, without moving physical row or source key.
    alt=[c for k,c in charts.items()if k[:2]==chart.key[:2]and k[3]==chart.key[3]and k[2]!=chart.key[2]and c.owner==chart.owner];alt.sort(key=lambda c:math_bridge.seed_of(seed,ob.raw,repr(c.key)))
    deranged=None;dk=None
    for c in alt:
        du,_=math_bridge._move(x[:64],c.delta_u,match=au);db,_=math_bridge._move(x[128:384],c.delta_b,positive=True,match=ab);deranged=math_bridge._assemble(x,du,db)
        if deranged is not None:dk=c.key;break
    if deranged is None:return None,'matched_deranged_residual_unavailable'
    out=dict(candidate=z,angle_sham=sham,deranged=deranged,angle_u=au,angle_binding=ab,deranged_source=dk);ns._return_matches(x,out);return out,'admitted_detached'

def calibrate(chart,pairs,charts,seed,all_fit_hashes):
    if len(pairs)!=2:return dict(qualified=False,reason='missing_actual_two_CAL_pairs'),()
    if any(parse(p.current.raw).template not in (2,3)or route(p.current.raw)!=chart.key for p in pairs):raise RuntimeError('same exact literal key CAL only')
    # Genuine physical CAL states, both time endpoints, not just distinct bytes.
    if len({math_bridge.sha(p.current.read)for p in pairs})<2 or len({math_bridge.sha(p.prior.read)for p in pairs})<2 or any(math_bridge.sha(o.read)in all_fit_hashes for p in pairs for o in (p.prior,p.current)):return dict(qualified=False,reason='CAL_physical_alias_or_repeat'),()
    details=[];anchors=[]
    for p in pairs:
        c=p.current
        if max(math_bridge.cos(c.q,q)for r,q in chart.fit_anchors)<CAL_Q:return dict(qualified=False,reason='CAL_query_neighborhood_absent',details=details),()
        out,why=proposals(c,chart,charts,seed)
        if out is None:return dict(qualified=False,reason=why,details=details),()
        ds={k:math_bridge.chord(out[k],p.prior.read)for k in ('candidate','angle_sham','deranged')};ds['stock']=math_bridge.chord(c.read,p.prior.read)
        ok=all(ds[z]-ds['candidate']>=CAL_MIN for z in ('stock','angle_sham','deranged'))
        details.append(dict(raw_sha=raw_sha(c),distances=ds,qualified=ok,angle_u=out['angle_u'],angle_binding=out['angle_binding'],deranged_source=repr(out['deranged_source'])))
        anchors.append((c.row,_readonly(c.q)))
    qualified=all(x['qualified']for x in details)
    return dict(qualified=qualified,reason='both_physical_CAL_qualified'if qualified else'CAL_gain_not_specific',details=details),tuple(anchors)if qualified else()

class SourceReadBridge:
    def __init__(self,all_endpoints,authority_prior,authority_current,seed):
        all_endpoints=tuple(all_endpoints);require(len(all_endpoints)==32,'all actual TRAIN source pre/post endpoints before any held read')
        self.all_fingerprints=frozenset(fp(o)for sp,a,b in all_endpoints for o in (a,b));self.all_reads=frozenset(x[2]for x in self.all_fingerprints);self.all_qrows=frozenset((q,r)for q,r,h in self.all_fingerprints);self.all_raw=frozenset(raw_sha(b)for sp,a,b in all_endpoints);own={b.owner for sp,a,b in all_endpoints};require(len(own)==1 and len(self.all_raw)==32,'complete actual current owner and distinct FIT/CAL raw sources');self.owner=next(iter(own))
        grouped=collections.defaultdict(list);valid=[];all_fit_hashes=set();fit_read_keys=collections.defaultdict(set);self.rejections=collections.Counter();self.seed=seed
        for split,a,b in all_endpoints:
            require(split in ('fit','cal')and a.raw==b.raw and route(a.raw)is not None,'actual source paired TRAIN endpoints only')
            if split=='fit':
                all_fit_hashes.update(math_bridge.sha(o.read)for o in (a,b))
                for o in (a,b):fit_read_keys[math_bridge.sha(o.read)].add(route(a.raw))
            if not pair_valid(a,b,authority_prior,authority_current):self.rejections['unqualified_stable_exclusive_paired_read']+=1;continue
            p=ns.PairedTrainingRead(split,a,b);valid.append(p);grouped[route(a.raw),split].append(p)
        self.charts={};self.cal={};self.novelty=None
        # All eight known literal role/ref A keys from actual source records.
        keys=sorted({route(a.raw)for sp,a,b in all_endpoints},key=repr);require(len(keys)==8,'prospective eight distinct old relation charts')
        for k in keys:
            ps=grouped[k,'fit']
            if len(ps)!=2:self.rejections['missing_two_valid_FIT_pairs']+=1;continue
            if len({math_bridge.sha(p.current.read)for p in ps})<2 or len({math_bridge.sha(p.prior.read)for p in ps})<2 or any(len(fit_read_keys[math_bridge.sha(o.read)])>1 for p in ps for o in (p.prior,p.current)):self.rejections['FIT_physical_alias_or_repeat']+=1;continue
            self.charts[k]=fit_chart(ps)
        for k,c in self.charts.items():self.cal[k]=calibrate(c,grouped[k,'cal'],self.charts,seed,all_fit_hashes)
        if any(p.split=='fit'for p in valid)and any(p.split=='cal'for p in valid):self.novelty=CompletePhysicalNovelty(valid,all_endpoints)
        if self.novelty is not None:require(self.novelty.fingerprints==self.all_fingerprints and self.novelty.train_raw==self.all_raw,'complete active novelty ledger includes every actual FIT/CAL endpoint')
        self.snapshot=self._snapshot();self.digest=self.fingerprint()
    def _snapshot(self):return {repr(k):dict(fit_raw_sha=c.fit_raw_sha,fit_qrows=[(r,math_bridge.sha(q))for r,q in c.fit_anchors],delta_u=c.delta_u.tolist(),delta_binding=c.delta_b.tolist(),CAL=self.cal[k][0],CAL_qrows=[(r,math_bridge.sha(q))for r,q in self.cal[k][1]])for k,c in self.charts.items()}
    def fingerprint(self):return ns.full_hash(dict(seed=self.seed,charts=self._snapshot(),all_actual_train=dict(owner=self.owner,rows=sorted(self.all_fingerprints),sources=sorted(self.all_raw)),novelty=None if self.novelty is None else ns.full_hash(dict(owner=self.novelty.owner,rows=sorted(self.novelty.fingerprints),sources=sorted(self.novelty.train_raw))),rejections=dict(self.rejections)))
    def physical_inventory(self,o):
        q,row,h=fp(o);raw_new=raw_sha(o)not in self.all_raw;tuple_new=(q,row,h)not in self.all_fingerprints;read_new=h not in self.all_reads
        return dict(raw_new=raw_new,tuple_new=tuple_new,read_new=read_new,q_row_new=(q,row)not in self.all_qrows,physical_novel=bool(o.eventful and raw_new and tuple_new and read_new),owner=o.owner)
    def transport(self,o):
        k=route(o.raw)
        if k not in self.charts:return None,'unseen_or_unqualified_source_chart'
        c=self.charts[k];cal,anchors=self.cal[k]
        if not cal['qualified']:return None,'local_CAL_unqualified'
        if not any(o.row==r and math_bridge.cos(o.q,q)>=USE_Q for r,q in c.fit_anchors+anchors):return None,'no_witnessed_native_row_and_query_anchor'
        return proposals(o,c,self.charts,self.seed)
