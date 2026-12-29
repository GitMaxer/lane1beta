"""RFC16: causal contextual policy credit, non-destructive hot/cold memory,
and evidence-verified affine gene consolidation.

RFC15 predictions and actual future receipts remain the source of evidence.
A context suggestion and persistence are evaluated in the SAME two-slot
resident budget. Raw genotype/lineage stays immutable in the cold archive;
the hot index and affine execution aliases are derived policy state.
"""
from dataclasses import dataclass
from fractions import Fraction
import json
import math
import numpy as np

from semantic_atlas import _id,_json,_unique
from atlas_adaptation import MAX_CHECKPOINT_BYTES,MAX_WORLDS
from semantic_genome import (SemanticGenome, restore as restore_genome, digest, hex_id,
                             capacity_limits, MAX_EXTENDED_CHARTS, MAX_EXTENDED_GENES,
                             _good, design)

HOT_LIMIT=6
COLD_PERIOD=4
CREDIT_DECAY=.85
SWITCH_COST=.025  # normalized engineering penalty, not measured energy
ALIAS_TOL=1e-9
VERIFY_WORLDS=3
AUDIT_PERIOD=16
EXTENDED_LIMITS=(MAX_EXTENDED_CHARTS,MAX_EXTENDED_GENES)


def _fraction(v):return Fraction.from_float(float(v))


def _encoded(q):return [str(q.numerator),str(q.denominator)]


def affine(gene):
    """Exact real-arithmetic affine coefficients of ORIGINAL binary64
    parameters, indexed by named feature. No floating equality hashing.
    """
    coef=tuple(tuple(_fraction(w)/_fraction(s) for w in row)
               for s,row in zip(gene.scale,gene.weights))
    offset=tuple(-sum((_fraction(c)*row[j] for c,row in zip(gene.center,coef)),Fraction())
                 for j in range(gene.weights.shape[1]))
    return coef,offset


def chart_signature(chart,genes):
    """Exact real-valued function class, NOT equivalence of provenance,
    nulls, calibration reliability, or floating evaluation order.
    """
    rows={};bias=[_fraction(v) for v in chart.bias]
    for k,gain in zip(chart.genes,chart.gains):
        scale=_fraction(gain);g=genes[k];a,b=affine(g)
        for f,row in zip(g.features,a):
            target=rows.setdefault(f,[Fraction() for _ in bias])
            for j,v in enumerate(row):target[j]+=scale*v
        for j,v in enumerate(b):bias[j]+=scale*v
    payload=[[f,[_encoded(q) for q in row]] for f,row in sorted(rows.items()) if any(row)]
    return digest([chart.schema.digest,chart.pin,payload,[_encoded(v) for v in bias]])


def _direction(gene):
    a,b=affine(gene);pivot=next((v for row in a for v in row if v),None)
    if pivot is None:return None
    # Requiring identical feature tuples ensures no extra geometric inputs.
    sig=digest([gene.schema.digest,gene.pin,gene.features,
                [[_encoded(q/pivot) for q in row] for row in a]])
    return sig,pivot,b


def _magnitude(gene):
    """Conservative magnitude envelope for the quantized monomial domain.
    Refuse ill-conditioned or extreme parameterizations; no alias on them.
    """
    if np.min(gene.scale)<1e-8 or np.max(np.abs(gene.center))>1e6 or np.max(np.abs(gene.weights))>1e6:return None
    bound=(1+gene.schema.step/2+1e-12)**3
    sums=((bound+np.abs(gene.center))/gene.scale)@np.abs(gene.weights)
    if not np.isfinite(sums).all() or np.max(sums)>1e8:return None
    # Generous IEEE-754 binary64 forward-error envelope: subtraction,
    # division, products and dot accumulation. Not a formal hardware proof.
    err=512*np.finfo(float).eps*(len(gene.features)+1)*np.maximum(1.,sums)
    return sums,err


@dataclass(frozen=True)
class AliasProof:
    target:str
    representative:str
    ratio:float
    shift:tuple
    bound:float


def alias_proof(rep,target):
    """Exact proportional affine slope proof + conservative roundoff gate.
    Output target(x) = ratio * rep(x) + shift in exact real arithmetic.
    """
    if rep.id==target.id or rep.schema!=target.schema or rep.pin!=target.pin or rep.features!=target.features:return None
    mr,mt=_magnitude(rep),_magnitude(target)
    if mr is None or mt is None:return None
    r,t=_direction(rep),_direction(target)
    if r is None or t is None or r[0]!=t[0]:return None
    ratio=t[1]/r[1]
    # The digest only proposes a candidate. Verify each exact rational
    # coefficient explicitly rather than treating a hash as equality.
    ra,_=affine(rep);ta,_=affine(target)
    if any(v!=ratio*u for rr,tr in zip(ra,ta) for u,v in zip(rr,tr)):return None
    if not Fraction(1,16)<=abs(ratio)<=16:return None
    shift=tuple(b-ratio*a for a,b in zip(r[2],t[2]))
    rr=float(ratio);ss=tuple(float(v) for v in shift)
    if not all(math.isfinite(v) for v in (rr,*ss)):return None
    R,eR=mr;T,eT=mt
    conversion=float(abs(_fraction(rr)-ratio))*R+np.asarray([float(abs(_fraction(x)-y)) for x,y in zip(ss,shift)])
    transform=128*np.finfo(float).eps*(abs(rr)*(R+eR)+np.abs(ss)+1.)
    bound=float(4*np.max(eT+abs(rr)*eR+conversion+transform))
    if not math.isfinite(bound) or bound>ALIAS_TOL:return None
    return AliasProof(target.id,rep.id,rr,ss,bound)


def aliases(genes,charts):
    # Oldest referenced representative is stable under subsequent births.
    ordered=tuple(dict.fromkeys(k for c in charts for k in c.genes))
    buckets={};out={}
    for k in ordered:
        g=genes[k]
        if _magnitude(g) is None:continue
        d=_direction(g)
        if d is None:continue
        group=buckets.setdefault(d[0],[])
        for rep in group:
            proof=alias_proof(genes[rep],g)
            if proof is not None:out[k]=proof;break
        else:group.append(k)
    return out


class PairedCredit:
    """Bounded exponentially decayed signed utility from actual paired
    forecasts; stratified by past-only volatility and cue cell.
    """
    def __init__(self):self.stats={}
    def _mean(self,key,prior,weight):
        n,s=self.stats.get(key,(0.,0.))
        return (s+weight*prior)/(n+weight)
    @staticmethod
    def _key(stratum,cell):
        if (type(stratum) is not str or stratum not in ("stable","volatile")
                or type(cell) is not tuple or len(cell)!=2
                or any(type(v) is not int or not 0<=v<=4 for v in cell)):
            raise ValueError("invalid paired credit domain")
        return stratum,cell
    def value(self,stratum,cell):
        self._key(stratum,cell)
        prior=.12 if stratum=="volatile" else -.15
        shared=self._mean((stratum,None),prior,2.)
        return self._mean((stratum,cell),shared,3.)
    def observe(self,stratum,cell,value):
        self._key(stratum,cell)
        if type(value) not in (int,float) or not math.isfinite(value) or not -1<=value<=1:
            raise ValueError("invalid paired credit")
        for key in ((stratum,None),(stratum,cell)):
            n,s=self.stats.get(key,(0.,0.));self.stats[key]=(CREDIT_DECAY*n+1.,CREDIT_DECAY*s+value)
    def payload(self):
        return [[a,None if b is None else list(b),n,s] for (a,b),(n,s) in
                sorted(self.stats.items(),key=lambda item:(item[0][0],item[0][1] is not None,item[0][1] or ()))]


@dataclass(frozen=True)
class Decision:
    persistence:str
    cue:str|None
    cell:tuple|None
    stratum:str
    value:float
    suspended:bool
    choice:str
    volatility:float


class HomeostaticGenome(SemanticGenome):
    """Opt-in RFC16. Paired policy changes only issued prediction when
    hot_index=False. Extended cold archive remains hard bounded; homeostasis
    is a computational index, not destructive archival forgetting.
    """
    @classmethod
    def from_genome(cls,base,*,policy="counterfactual",hot_index=True,hot_limit=HOT_LIMIT,
                    consolidate=True,extended=True):
        if base.pending is not None:raise ValueError("live source genome")
        if (policy not in ("counterfactual","raw","persistence") or type(hot_index) is not bool
                or type(consolidate) is not bool or type(extended) is not bool
                or type(hot_limit) is not int or not 1<=hot_limit<=8):
            raise ValueError("invalid homeostasis configuration")
        limits=EXTENDED_LIMITS if extended else base.archive_limits
        blob,h=base.checkpoint()
        plain=restore_genome(blob,expected_digest=h,role_snapshot=base.pin,archive_limits=limits)
        m=cls.__new__(cls);m.__dict__.update(plain.__dict__)
        m.policy=policy;m.hot_index=hot_index;m.hot_limit=hot_limit;m.consolidate=consolidate
        m.credit=PairedCredit();m.volatility=0.;m.dwell=0;m.comparisons=0
        m.activity={};m.hot=();m.home_cursor=0;m.alias_state={};m._decision=None;m._alias_checks={};m._alias_stats={}
        m._refresh()
        # Prefer persistent chart and recently resident originals; preserve
        # chart IDs and historical evidence, even outside the hot index.
        for k in (m.active,*m.residents,*(c.id for c in reversed(m.charts))):
            if k not in m.hot and m.classes[k] not in {m.classes[v] for v in m.hot} and len(m.hot)<m.hot_limit:
                m.hot+=(k,)
        return m

    def _refresh(self):
        self.classes={c.id:chart_signature(c,self.genes) for c in self.charts}
        self.proofs=aliases(self.genes,self.charts) if self.consolidate else {}
        for k,r in self.alias_state.items():
            if k not in self.proofs or r["representative"]!=self.proofs[k].representative:
                raise ValueError("unstable alias lineage")

    def _select(self,cell):
        residents,raw_issued,routed=super()._select(cell)
        prior=self.active;hint=residents[0] if routed else None
        # Volatility is from previous fully evaluated incumbent outcomes.
        stratum="volatile" if self.suspended or self.volatility>=.45 else "stable"
        val=self.credit.value(stratum,cell) if hint is not None and hint!=prior else 0.
        # If both alternatives differ, retain precisely the matched pair.
        if hint is not None and hint!=prior:
            if self.policy=="raw" or (self.policy=="counterfactual" and val>0.):
                issued=hint;choice="cue"
            else:
                issued=None if self.suspended else prior;choice="null" if issued is None else "persistence"
        else:
            issued=None if self.policy=="persistence" and self.suspended else raw_issued
            choice="null" if issued is None else "agreement" if hint else "persistence"
        if self.hot_index and not (hint is not None and hint!=prior):
            primary=residents[0]
            # Cold charts are never deleted; periodically reserve the shadow
            # for the least recently fully tested cold chart.
            hot_classes={self.classes[k] for k in self.hot}
            cold=[c.id for c in self.charts if c.id!=primary and self.classes[c.id] not in hot_classes]
            warm=[k for k in self.hot if k!=primary and self.classes[k]!=self.classes[primary]]
            if cold and self.home_cursor%COLD_PERIOD==0:
                shadow=min(cold,key=lambda k:(self.activity.get(k,(0,0,-1,-1))[2],k))
            elif warm:shadow=warm[self.home_cursor%len(warm)]
            elif cold:shadow=min(cold,key=lambda k:(self.activity.get(k,(0,0,-1,-1))[2],k))
            else:shadow=residents[1] if len(residents)>1 else None
            residents=(primary,) if shadow is None else (primary,shadow)
        self._decision=Decision(prior,hint,cell,stratum,val,self.suspended,choice,self.volatility)
        return residents,issued,routed

    def _contributions(self,q,cols,keys,features):
        if not self.consolidate or not self.proofs:
            g,values=super()._contributions(q,cols,keys,features)
            self._alias_stats["evaluated"]+=len(q)*len(keys)
            return g,values
        x=design(q,cols,features,self.schema.step);pos={f:i for i,f in enumerate(features)}
        cache={};out={}
        def evaluate(k):
            if k not in cache:
                cache[k]=self.genes[k].contribute(x[:,[pos[f] for f in self.genes[k].features]])
                self._alias_stats["evaluated"]+=len(q)
            return cache[k]
        domain=(1+self.schema.step/2+1e-12)**3
        for k in keys:
            proof=self.proofs.get(k);state=self.alias_state.get(k)
            if proof is None or (state and state["revoked"]) or np.max(np.abs(x))>domain:
                out[k]=evaluate(k);continue
            rep=evaluate(proof.representative);reconstructed=proof.ratio*rep+np.asarray(proof.shift)
            certified=bool(state and len(state["worlds"])==VERIFY_WORLDS)
            # Keep the fixed periodic audit, but an absent alias may miss
            # every scheduled world. Audit on its next actual use once overdue.
            # Legacy checkpoints lack a cursor: conservatively reverify at
            # first use rather than inventing an historical audit time.
            last_cursor=state.get("last_cursor") if state else None
            overdue=last_cursor is None or self.home_cursor+1-last_cursor>=AUDIT_PERIOD
            audit=not certified or self.home_cursor%AUDIT_PERIOD==0 or overdue
            if audit:
                original=evaluate(k);diff=float(np.max(np.abs(reconstructed-original)))
                ok=math.isfinite(diff) and diff<=proof.bound
                self._alias_checks[k]=(ok,diff if math.isfinite(diff) else None)
                out[k]=reconstructed if certified and ok else original
                if certified and ok:self._alias_stats["reconstructed"]+=len(q)
            else:
                out[k]=reconstructed;self._alias_stats["reconstructed"]+=len(q)
        return out,{f:x[:,i] for f,i in pos.items()}

    def issue(self,store,bindings,cue=None):
        # Do not let a rejected second issue destroy pending auxiliary proof.
        if self.pending is not None:raise ValueError("live homeostasis ticket")
        self._decision=None;self._alias_checks={};self._alias_stats={"evaluated":0,"reconstructed":0}
        try:return super().issue(store,bindings,cue)
        except Exception:
            self._decision=None;self._alias_checks={};self._alias_stats={}
            raise

    def _probe_reliable(self,loss,null,chart):
        if not self.hot_index:return super()._probe_reliable(loss,null,chart)
        # A small prefix has weaker evidence. A narrow skill gate and
        # subsequent full-world probation prevent false memory certainty.
        return loss<=max(4*chart.cal_loss,.08*null,1e-12)

    def _retain_on_provisional_recall(self):
        return self.hot_index

    def _touch(self,k):
        if not self.hot_index:return (),()
        old=self.hot;sig=self.classes[k]
        hot=tuple(v for v in old if self.classes[v]!=sig)+(k,)
        if len(hot)>self.hot_limit:
            def utility(v):
                wins,total,_,seen=self.activity.get(v,(0,0,-1,-1))
                age=max(0,self.home_cursor-seen) if seen>=0 else self.home_cursor+1
                return ((wins+1)/(total+2)/(1+age/8),seen,v)
            victim=min((v for v in hot if v!=k),key=utility)
            hot=tuple(v for v in hot if v!=victim)
        self.hot=hot
        return tuple(v for v in old if v not in hot),tuple(v for v in hot if v not in old)

    def observe(self,ticket,outcomes):
        if ticket is not self.pending or self._decision is None:raise ValueError("unmatched arbitration receipt")
        d=self._decision
        # Capture before superclass changes the active chart / archive.
        old_hot=self.hot;old_size=len(self.charts);old_active=self.active
        # Super validates outcome shape, finite losses and exact replay before
        # committing. Invalid outcomes leave auxiliary evidence uncommitted.
        rec=super().observe(ticket,outcomes)
        y=np.asarray([outcomes[e] for e in ticket.events],dtype=float)
        self.home_cursor+=1
        inc_loss=rec["losses"][d.persistence]
        inc_null=float(np.mean((self.by_id[d.persistence].bias-y)**2))
        inc_good=_good(inc_loss,inc_null,self.by_id[d.persistence])
        self.volatility=.8*self.volatility+.2*float(not inc_good)
        self.dwell=min(MAX_WORLDS,self.dwell+1) if inc_good and self.active==old_active else 0
        cue_loss=None;continuity_loss=rec["fallback_loss"] if d.suspended else inc_loss
        net=None;regret=None
        if d.cue is not None and d.cue!=d.persistence:
            cue_loss=rec["losses"][d.cue]
            scale=max(continuity_loss,cue_loss,rec["fallback_loss"],1e-12)
            advantage=(continuity_loss-cue_loss)/scale
            net=float(np.clip(advantage-SWITCH_COST,-1.,1.))
            self.credit.observe(d.stratum,d.cell,net);self.comparisons+=1
            chosen=cue_loss if ticket.issued==d.cue else continuity_loss
            regret=chosen-min(cue_loss,continuity_loss)
        if len(self.charts)!=old_size:self._refresh()
        for k,l in rec["losses"].items():
            null=float(np.mean((self.by_id[k].bias-y)**2));good=_good(l,null,self.by_id[k])
            wins,total,last,success=self.activity.get(k,(0,0,-1,-1))
            if total>=64:wins//=2;total//=2
            self.activity[k]=(wins+int(good),total+1,self.home_cursor,self.home_cursor if good else success)
        promoted=();evicted=()
        # Only successful FULL-world resident, or independently calibrated
        # birth, changes hot membership. Prefix recall is provisional.
        if len(self.charts)!=old_size or (self.active in rec["losses"] and
                _good(rec["losses"][self.active],float(np.mean((self.by_id[self.active].bias-y)**2)),self.by_id[self.active])):
            evicted,promoted=self._touch(self.active)
        certified=[];revoked=[]
        for k,(ok,diff) in self._alias_checks.items():
            proof=self.proofs[k]
            state=self.alias_state.setdefault(k,dict(representative=proof.representative,worlds=[],errors=[],revoked=False,
                                                     audits=0,last=None))
            state["audits"]+=1;state["last"]=ticket.world;state["last_cursor"]=self.home_cursor
            if not ok:state["revoked"]=True;revoked.append(k)
            elif not state["revoked"] and len(state["worlds"])<VERIFY_WORLDS:
                state["worlds"].append(ticket.world);state["errors"].append(diff)
                if len(state["worlds"])==VERIFY_WORLDS:certified.append(k)
        stats=self._alias_stats
        self._decision=None;self._alias_checks={};self._alias_stats={}
        rec.update(arbitration=d.choice,stratum=d.stratum,prior_credit=d.value,prior_volatility=d.volatility,
                   cue_candidate=d.cue,persistence=d.persistence,continuity_loss=continuity_loss,
                   cue_loss=cue_loss,net_credit=net,paired_regret=regret,
                   hot_size=len(self.hot),cold_size=len(self.charts)-len(self.hot),
                   functional_classes=len(set(self.classes.values())),hot_evicted=evicted,hot_promoted=promoted,
                   provisional_recall=bool(self.hot_index and rec["recall"] is not None),
                   cold_full_revival=bool(self.active in promoted and self.active in rec["losses"] and
                                           self.classes[self.active] not in {self.classes[k] for k in old_hot}),
                   alias_certified=tuple(certified),alias_revoked=tuple(revoked),
                   evaluated_gene_rows=stats["evaluated"]+ticket.probe_gene_rows,reconstructed_gene_rows=stats["reconstructed"])
        return rec

    def checkpoint(self):
        if self.pending is not None or self._decision is not None:raise ValueError("live homeostasis ticket")
        base,h=super().checkpoint()
        p=dict(version=1,base=json.loads(base),archive_limits=self.archive_limits,policy=self.policy,
               hot_index=self.hot_index,hot_limit=self.hot_limit,consolidate=self.consolidate,
               volatility=self.volatility,dwell=self.dwell,comparisons=self.comparisons,credit=self.credit.payload(),
               hot=self.hot,home_cursor=self.home_cursor,
               activity=[[k,*v] for k,v in sorted(self.activity.items())],
               alias_state=[[k,v] for k,v in sorted(self.alias_state.items())])
        sha=digest(p);blob=_json(dict(payload=p,sha256=sha))
        if len(blob)>MAX_CHECKPOINT_BYTES:raise ValueError("homeostasis checkpoint budget")
        return blob,sha


def restore(blob,*,expected_digest,role_snapshot):
    if type(blob) is not bytes or len(blob)>MAX_CHECKPOINT_BYTES:raise ValueError("homeostasis checkpoint budget")
    env=json.loads(blob,object_pairs_hook=_unique,parse_constant=lambda v:(_ for _ in ()).throw(ValueError(v)))
    if type(env) is not dict or set(env)!={"payload","sha256"}:raise ValueError("homeostasis envelope")
    p=env["payload"];h=digest(p)
    required={"version","base","archive_limits","policy","hot_index","hot_limit","consolidate",
              "volatility","dwell","comparisons","credit","hot","home_cursor","activity","alias_state"}
    if (type(p) is not dict or set(p)!=required or h!=expected_digest or h!=env["sha256"]
            or type(p["version"]) is not int or p["version"]!=1):raise ValueError("homeostasis scope")
    limits=None if p["archive_limits"] is None else tuple(p["archive_limits"])
    capacity_limits(limits)
    base=restore_genome(_json(p["base"]),expected_digest=p["base"]["sha256"],role_snapshot=role_snapshot,archive_limits=limits)
    m=HomeostaticGenome.from_genome(base,policy=p["policy"],hot_index=p["hot_index"],hot_limit=p["hot_limit"],
                                    consolidate=p["consolidate"],extended=False)
    if (type(p["home_cursor"]) is not int or not 0<=p["home_cursor"]<=m.cursor
            or type(p["comparisons"]) is not int or not 0<=p["comparisons"]<=p["home_cursor"]
            or type(p["dwell"]) is not int or not 0<=p["dwell"]<=p["home_cursor"]
            or type(p["volatility"]) not in (int,float) or not 0<=p["volatility"]<=1
            or type(p["hot"]) is not list or not 1<=len(p["hot"])<=m.hot_limit
            or len(set(p["hot"]))!=len(p["hot"]) or not set(p["hot"])<=set(m.by_id)
            or len({m.classes[k] for k in p["hot"]})!=len(p["hot"])):
        raise ValueError("invalid homeostasis state")
    m.home_cursor=p["home_cursor"];m.comparisons=p["comparisons"];m.dwell=p["dwell"];m.volatility=p["volatility"];m.hot=tuple(p["hot"])
    if type(p["credit"]) is not list or len(p["credit"])>52 or (p["credit"] and not m.comparisons):raise ValueError("paired credit budget")
    for s,cell,n,v in p["credit"]:
        key=(s,None if cell is None else tuple(cell))
        if (s not in ("stable","volatile") or (cell is not None and (len(cell)!=2 or any(type(a) is not int or not 0<=a<=4 for a in cell)))
                or key in m.credit.stats or type(n) not in (float,int) or type(v) not in (float,int)
                or not math.isfinite(n) or not math.isfinite(v) or not 1<=n<=1/(1-CREDIT_DECAY)+1e-12 or abs(v)>n+1e-12):
            raise ValueError("invalid paired credit")
        m.credit.stats[key]=(n,v)
    if type(p["activity"]) is not list or len(p["activity"])>len(m.charts):raise ValueError("activity budget")
    for k,w,n,last,success in p["activity"]:
        if (k not in m.by_id or k in m.activity or any(type(v) is not int for v in (w,n,last,success))
                or not 0<=w<=n<=64 or n<1 or not 1<=last<=m.home_cursor or not -1<=success<=last
                or (w>0 and success<1)):raise ValueError("invalid activity history")
        m.activity[k]=(w,n,last,success)
    if type(p["alias_state"]) is not list or len(p["alias_state"])>len(m.proofs):raise ValueError("alias budget")
    for k,r in p["alias_state"]:
        proof=m.proofs.get(k)
        if (proof is None or k in m.alias_state or type(r) is not dict
                or set(r) not in ({"representative","worlds","errors","revoked","audits","last"},
                                   {"representative","worlds","errors","revoked","audits","last","last_cursor"})
                or r["representative"]!=proof.representative or type(r["worlds"]) is not list
                or len(r["worlds"])>VERIFY_WORLDS or len(set(r["worlds"]))!=len(r["worlds"])
                or not set(r["worlds"])<=m.worlds or type(r["errors"]) is not list or len(r["errors"])!=len(r["worlds"])
                or not all(type(v) in (float,int) and math.isfinite(v) and 0<=v<=proof.bound for v in r["errors"])
                or type(r["revoked"]) is not bool or type(r["audits"]) is not int
                or not max(1,len(r["worlds"]))<=r["audits"]<=m.home_cursor or r["last"] not in m.worlds
                or ("last_cursor" in r and (type(r["last_cursor"]) is not int
                     or not r["audits"]<=r["last_cursor"]<=m.home_cursor))):
            raise ValueError("invalid alias evidence")
        m.alias_state[k]=r
    if m.checkpoint()!=(blob,h):raise ValueError("noncanonical homeostasis checkpoint")
    return m
