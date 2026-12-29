"""RFC17: frozen functional subspaces, paired certification, and transfer.

An execution quotient never replaces the source gene. Materialized transfer
births use the inherited RFC15 evidence partitions and chart lineage; a
coefficient basis and independent decoder replace the scalar whole-gene gain
during candidate construction. No law or semantic role labels enter training.
"""
from dataclasses import dataclass
from fractions import Fraction
import json
import math
import numpy as np

from semantic_atlas import _json,_unique,_id,_ridge
from emergent_roles import _frozen
from atlas_adaptation import MAX_CHECKPOINT_BYTES,MAX_WORLDS
from morphogenesis import MAX_FEATURES,MAX_PRIMITIVES,primitives,validate_features
from semantic_genome import (Gene,Chart,chart_features,capacity_limits,partition,
                             design,digest,_loss,hex_id)
from genome_homeostasis import (HomeostaticGenome,restore as restore_homeostasis,
                                 affine,_magnitude)

MAX_RANK=4
MAX_ATOMS=64
MAX_SELECTED=8
MAX_CERTIFICATES=64
MAX_PLAN_CACHE=128
VERIFY_WORLDS=3
AUDIT_PERIOD=16
# Absolute feature-domain error threshold. Empirical future risk gate below
# is separate, and never authorizes an algebraically unsafe approximation.
GENE_TOL=2e-5
CHART_TOL=5e-5
REL_LOSS_TOL=.002
RIDGE=.01
MIN_SELECT_IMPROVEMENT=.005


def _f(x):return Fraction.from_float(float(x))


def _matrix(genes,keys,features):
    pos={f:i for i,f in enumerate(features)}
    d=genes[keys[0]].weights.shape[1];m=np.zeros((len(features),len(keys)*d))
    for j,k in enumerate(keys):
        g=genes[k]
        m[[pos[f] for f in g.features],j*d:(j+1)*d]=g.weights/g.scale[:,None]
    return m


def column_basis(matrix,max_rank=MAX_RANK):
    """Deterministic pivoted modified Gram-Schmidt on normalized existing
    slope columns, not on transfer outcomes. Reorthogonalize; retain a
    bounded number of independent directions. Return selected column and
    normalized direction; large absolute slope cannot dominate by scale.
    """
    a=np.asarray(matrix,dtype=float)
    if a.ndim!=2 or not a.size or not np.isfinite(a).all():return ()
    scales=np.max(np.abs(a),axis=0);valid=scales>1e-12
    a=a[:,valid]/scales[valid] if valid.any() else np.empty((len(a),0))
    indices=np.flatnonzero(valid)
    out=[];orth=[]
    for _ in range(min(max_rank,len(indices),len(a))):
        residual=a.copy()
        for __ in range(2):
            for u in orth:residual-=u[:,None]*(u@residual)[None,:]
        norm=np.linalg.norm(residual,axis=0)
        if not len(norm):break
        j=int(np.argmax(norm))
        if norm[j]<1e-7:break
        # Freeze the original normalized column, not the residual: this
        # preserves an observed functional direction and interpretable origin.
        out.append((int(indices[j]),_frozen(a[:,j].copy())))
        orth.append(residual[:,j]/norm[j])
    return tuple(out)


@dataclass(frozen=True)
class Module:
    keys:tuple
    features:tuple
    basis:np.ndarray
    decoder:np.ndarray
    offset:np.ndarray
    bounds:tuple
    raw_macs:int
    factored_macs:int
    id:str


def module_proof(genes,keys):
    """Rank-restricted shared functional subspace. Pair or singleton, with
    overlapping OR distinct sparse feature supports (zero padding). Permit
    execution only when the actual resident support already includes the
    union and the contraction has a strict multiply-count advantage.
    Check float basis/decoder against exact rational source coefficients.
    """
    keys=tuple(sorted(keys))
    if len(keys) not in (1,2) or len(set(keys))!=len(keys):return None
    gs=[genes[k] for k in keys];g=gs[0]
    if any(v.schema!=g.schema or v.pin!=g.pin or v.weights.shape[1]!=g.weights.shape[1] for v in gs):return None
    if any(_magnitude(v) is None for v in gs):return None
    fs=tuple(sorted({f for v in gs for f in v.features}))
    try:validate_features(g.schema,fs)
    except ValueError:return None
    mat=_matrix(genes,keys,fs);d=g.weights.shape[1]
    raw=sum(len(v.features)*d for v in gs)
    pos={f:i for i,f in enumerate(fs)}
    actual=[];offset=[]
    for v in gs:
        a,b=affine(v);rows={f:row for f,row in zip(v.features,a)}
        actual.extend(tuple(rows.get(f,(Fraction(),)*d)[j] for f in fs) for j in range(d))
        offset.extend(b)
    domain=Fraction.from_float((1+g.schema.step/2+1e-12)**3)
    directions=column_basis(mat)
    if not directions:return None
    for rank in range(1,len(directions)+1):
        cost=rank*(len(fs)+d*len(gs))
        # Include one raw paired audit every AUDIT_PERIOD uses. A
        # permanent arithmetic deficit cannot be rescued by certification.
        if cost*AUDIT_PERIOD>=raw*(AUDIT_PERIOD-1):break
        basis=np.column_stack([v for _,v in directions[:rank]])
        # Refuse ill-conditioned or large projected decoder values.
        if np.linalg.cond(basis)>1e5:break
        decoder=np.linalg.lstsq(basis,mat,rcond=None)[0]
        if not np.isfinite(decoder).all() or np.max(np.abs(decoder))>1e6:continue
        offsets=np.asarray([float(q) for q in offset])
        if not np.isfinite(offsets).all():continue
        # Exact-residual L1 envelope on every column. Add conservative
        # source and two-stage binary64 contraction rounding allowances.
        rb=[[_f(v) for v in row] for row in basis]
        rd=[[_f(v) for v in row] for row in decoder]
        eps=np.finfo(float).eps
        bounds=[]
        for j,t in enumerate(actual):
            residual=sum((abs(t[i]-sum((rb[i][r]*rd[r][j] for r in range(rank)),Fraction()))
                          for i in range(len(fs))),Fraction())
            residual=domain*residual+abs(offset[j]-_f(offsets[j]))
            original=_magnitude(gs[j//d])[1][j%d]
            magnitude=float(domain)* (np.abs(basis).sum(axis=0)@np.abs(decoder[:,j]))+abs(offsets[j])
            rounding=512*eps*(len(fs)+rank+2)*max(1.,magnitude)
            bounds.append(float(residual)+4*(float(original)+rounding))
        per=tuple(max(bounds[j*d:(j+1)*d]) for j in range(len(gs)))
        if all(math.isfinite(v) and v<=GENE_TOL for v in per):
            payload=[keys,fs,basis.tolist(),decoder.tolist(),offsets.tolist(),per]
            return Module(keys,fs,_frozen(basis),_frozen(decoder),_frozen(offsets),per,raw,cost,digest(payload))
    return None


@dataclass(frozen=True)
class Atom:
    source:str
    column:int
    features:tuple
    vector:np.ndarray
    id:str


def atom_bank(genes):
    """Source coefficient columns grouped by sparse support. Partial
    directions of a gene are reusable even if the whole gene is unrelated
    to another. Deduplicate linear span within identical feature support.
    At most 64 atoms; first-birth lineage is not overwritten.
    """
    groups={}
    for k,g in sorted(genes.items()):
        if _magnitude(g) is not None:groups.setdefault(g.features,[]).append(k)
    atoms=[]
    for fs,keys in sorted(groups.items()):
        d=genes[keys[0]].weights.shape[1]
        mat=_matrix(genes,keys,fs)
        for col,v in column_basis(mat):
            src=keys[col//d];j=col%d
            identity=digest([src,j,fs,v.tolist()])
            atoms.append(Atom(src,j,fs,v,identity))
    return tuple(sorted(atoms,key=lambda a:a.id)[:MAX_ATOMS])


def _atom_design(x,features,atoms):
    pos={f:i for i,f in enumerate(features)}
    return np.column_stack([x[:,[pos[f] for f in a.features]]@a.vector for a in atoms])


def materialize(schema,pin,atoms,decoder,bias):
    fs=tuple(sorted({f for a in atoms for f in a.features}))
    validate_features(schema,fs)
    pos={f:i for i,f in enumerate(fs)}
    coef=np.zeros((len(fs),decoder.shape[1]))
    for a,row in zip(atoms,decoder):
        for f,v in zip(a.features,a.vector):coef[pos[f]]+=v*row
    return Gene(schema,pin,fs,np.zeros(len(fs)),np.ones(len(fs)),coef),np.asarray(bias)


def fit_abstraction(genes,charts,tr,sv,schema,pin):
    """Fit only an independent decoder over frozen scalar directions.
    Same measured coordinates as RFC15; selection worlds choose depth.
    The actual accepted chart is materialized into the canonical gene bank.
    """
    bank=atom_bank(genes)
    if not bank:return None
    fs=tuple(sorted({f for a in bank for f in a.features}))
    x,y,w=partition(tr,fs,schema.step);v,z,u=partition(sv,fs,schema.step)
    raw=_atom_design(x,fs,bank);vv=_atom_design(v,fs,bank)
    mean=w@raw
    centered=raw-mean
    scale=np.maximum(np.sqrt(w@(centered**2)),1e-9)
    a=centered/scale;val=(vv-mean)/scale;target=w@y;res=y-target
    null=_loss(z,target,u);best=None;chosen=[]
    for _ in range(min(MAX_SELECTED,len(bank))):
        scores=np.sum((a.T@(w[:,None]*res))**2,axis=1)
        if chosen:scores[chosen]=-np.inf
        pick=None
        for i in np.argsort(-scores,kind="stable"):
            if not np.isfinite(scores[i]):break
            support=tuple(sorted({f for j in chosen+[int(i)] for f in bank[j].features}))
            if len(support)<=MAX_FEATURES and len(primitives(support))<=MAX_PRIMITIVES:
                pick=int(i);break
        if pick is None:break
        chosen.append(pick);ix=tuple(sorted(chosen))
        coef=_ridge(a,y-target,w,ix,RIDGE)
        decoder=coef/scale[list(ix),None];bias=target-mean[list(ix)]@decoder
        selected=tuple(bank[j] for j in ix)
        gene,offset=materialize(schema,pin,selected,decoder,bias)
        pred=val[:,ix]@coef+target
        loss=_loss(z,pred,u)
        # Compare actual materialized predictor on validation too.
        pos={f:i for i,f in enumerate(fs)}
        deployed=gene.contribute(v[:,[pos[f] for f in gene.features]])+offset
        loss=max(loss,_loss(z,deployed,u))
        parents=tuple(sorted({next(c.id for c in charts if atom.source in c.genes) for atom in selected}))
        chart=Chart(schema,pin,(gene.id,),np.ones(1),offset,0.,0.,parents,"flat")
        objective=loss+.003*null*len(ix)*y.shape[1]
        detail=dict(atoms=[dict(id=t.id,source=t.source,column=t.column) for t in selected],
                    decoder=decoder.tolist(),bias=offset.tolist(),coefficients=decoder.size+len(offset),
                    available_atoms=len(bank),selection_loss=loss,selection_null=null,
                    fit_rows=len(x),selection_rows=len(v))
        item=(objective,tuple(t.id for t in selected),chart,gene,loss,detail)
        if best is None or item[:2]<best[:2]:best=item
        res=y-target-a[:,ix]@coef
    return best


def _prior_owners(charts,atoms):
    return tuple(sorted({next(c.id for c in charts if a.source in c.genes) for a in atoms}))


def validate_births(m):
    """Revalidate materialized lineage from pre-birth source genes. A
    valid outer digest alone is insufficient to transplant a decoder.
    """
    prior=[];known={}
    receipts=iter(json.loads(r) for r in m.receipts)
    for c in m.charts:
        if c.kind!="import":
            r=next(receipts)
            a=r.get("abstraction")
            if "abstraction" in r:
                fields={"atoms","decoder","bias","coefficients","available_atoms","selection_loss","selection_null",
                        "fit_rows","selection_rows","baseline_selection","flat_selection"}
                if c.kind!="flat" or r["mode"]!="inherited" or type(a) is not dict or set(a)!=fields:raise ValueError("abstraction receipt")
                bank=atom_bank(known);by={t.id:t for t in bank}
                if (type(a["atoms"]) is not list or not 1<=len(a["atoms"])<=MAX_SELECTED
                        or a["available_atoms"]!=len(bank)):raise ValueError("atom budget")
                ids=[];atoms=[]
                for spec in a["atoms"]:
                    if type(spec) is not dict or set(spec)!={"id","source","column"} or spec["id"] not in by:raise ValueError("unbound atom")
                    t=by[spec["id"]]
                    if t.source!=spec["source"] or t.column!=spec["column"]:raise ValueError("atom source")
                    ids.append(t.id);atoms.append(t)
                if ids!=sorted(set(ids)):raise ValueError("duplicate or misordered atoms")
                d=len(c.bias);dec=np.asarray(a["decoder"],dtype=float);bias=np.asarray(a["bias"],dtype=float)
                if (dec.shape!=(len(atoms),d) or bias.shape!=(d,) or not np.isfinite(dec).all()
                        or not np.isfinite(bias).all() or a["coefficients"]!=dec.size+d or r.get("fit_coefficients")!=a["coefficients"]
                        or type(a["fit_rows"]) is not int or not 2<=a["fit_rows"]<=128
                        or type(a["selection_rows"]) is not int or not 2<=a["selection_rows"]<=128
                        or not all(type(a[k]) in (int,float) and math.isfinite(a[k]) and a[k]>=0
                                   for k in ("selection_loss","selection_null","baseline_selection","flat_selection"))
                        or a["selection_loss"]!=r["selection_loss"] or a["flat_selection"]!=r["flat_selection"]
                        or a["selection_loss"]>=a["baseline_selection"]-MIN_SELECT_IMPROVEMENT*a["selection_null"]
                        or a["selection_loss"]>a["flat_selection"]+.03*a["selection_null"]):
                    raise ValueError("invalid abstraction selection")
                gene,offset=materialize(m.schema,m.pin,atoms,dec,bias)
                if (c.genes!=(gene.id,) or c.parents!=_prior_owners(prior,atoms)
                        or not np.array_equal(c.gains,np.ones(1)) or not np.array_equal(c.bias,offset)):
                    raise ValueError("abstraction materialization")
        prior.append(c);known.update((k,m.genes[k]) for k in c.genes)


class ModularGenome(HomeostaticGenome):
    """Opt-in RFC17. A single shared execution module per world; RFC16
    exact affine aliases take priority. Source IDs remain authoritative.
    """
    @classmethod
    def from_homeostasis(cls,base,*,execution=True,transfer=True):
        if type(execution) is not bool or type(transfer) is not bool:raise ValueError("module policy")
        if type(base) is not HomeostaticGenome:raise ValueError("RFC16 migration requires plain homeostasis")
        blob,h=base.checkpoint()
        plain=restore_homeostasis(blob,expected_digest=h,role_snapshot=base.pin)
        m=cls.__new__(cls);m.__dict__.update(plain.__dict__)
        m.execution=execution;m.transfer=transfer;m.module_state={}
        m._module_cache={};m._module_pending=None;m._module_stats=None
        return m

    def _refine_proposal(self,candidate,selection,new_genes,tr,sv,flat,flat_selection,mode):
        if not self.transfer or mode!="inherited" or self.mode!="genome":
            return candidate,selection,new_genes,None
        proposal=fit_abstraction(self.genes,self.charts,tr,sv,self.schema,self.pin)
        if proposal is None:return candidate,selection,new_genes,None
        _,_,chart,gene,loss,detail=proposal
        null=detail["selection_null"]
        if (loss>=selection-MIN_SELECT_IMPROVEMENT*null or loss>flat_selection+.03*null
                or len(self.genes)+int(gene.id not in self.genes)>capacity_limits(self.archive_limits)[1]):
            return candidate,selection,new_genes,None
        detail.update(baseline_selection=selection,flat_selection=flat_selection)
        return chart,loss,(gene,),detail

    def _proof(self,keys):
        if keys not in self._module_cache:
            if len(self._module_cache)>=MAX_PLAN_CACHE:self._module_cache.pop(next(iter(self._module_cache)))
            self._module_cache[keys]=module_proof(self.genes,keys)
        return self._module_cache[keys]

    def _eligible(self,proof):
        # Account for amplification by all archived chart gains. This also
        # protects newly created charts without changing old certificates.
        if proof is None:return False
        bs=dict(zip(proof.keys,proof.bounds))
        return all(sum(abs(g)*bs.get(k,0.) for k,g in zip(c.genes,c.gains))<=CHART_TOL for c in self.charts)

    def _choose(self,keys):
        if not self.execution:return None
        # Keep older exact-alias machinery in control of its own inputs.
        excluded=set(self.proofs)|{p.representative for p in self.proofs.values()}
        keep=tuple(k for k in keys if k not in excluded)
        candidates=[]
        for i,k in enumerate(keep):
            for ks in ((k,),*((k,j) for j in keep[i+1:])):
                p=self._proof(ks)
                if not self._eligible(p):continue
                state=self.module_state.get(p.id)
                if state is not None and state["revoked"]:continue
                if state is None and len(self.module_state)>=MAX_CERTIFICATES:continue
                # Prioritize actual net benefit including the scheduled audit.
                certified=state is not None and len(state["worlds"])==VERIFY_WORLDS
                score=p.raw_macs-p.factored_macs
                candidates.append((-score,-int(certified),p.id,p))
        return min(candidates,key=lambda x:x[:3])[-1] if candidates else None

    def issue(self,store,bindings,cue=None):
        if self.pending is not None:raise ValueError("live modular ticket")
        self._module_pending=None
        self._module_stats=dict(module=None,group_gene_count=0,raw_reference_macs=0,
                                raw_macs=0,factored_macs=0,audit=False,modular_issued=False)
        try:return super().issue(store,bindings,cue)
        except Exception:
            self._module_pending=None;self._module_stats=None
            raise

    def _contributions(self,q,cols,keys,features):
        p=self._choose(keys)
        if p is None:return super()._contributions(q,cols,keys,features)
        x=design(q,cols,features,self.schema.step);pos={f:i for i,f in enumerate(features)}
        domain=(1+self.schema.step/2+1e-12)**3
        if not np.isfinite(x).all() or np.max(np.abs(x))>domain:return super()._contributions(q,cols,keys,features)
        remaining=tuple(k for k in keys if k not in p.keys)
        # Reuse the already computed feature design for nonmodule raw genes
        # whenever RFC16 has no active alias plan. Otherwise defer to it.
        if remaining and self.proofs:
            g,_=super()._contributions(q,cols,remaining,features)
        else:
            g={k:self.genes[k].contribute(x[:,[pos[f] for f in self.genes[k].features]]) for k in remaining}
            self._alias_stats["evaluated"]+=len(q)*len(remaining)
        rows=len(q);d=self.genes[p.keys[0]].weights.shape[1]
        z=(x[:,[pos[f] for f in p.features]]@p.basis)@p.decoder+p.offset
        reconstructed={k:z[:,j*d:(j+1)*d] for j,k in enumerate(p.keys)}
        state=self.module_state.get(p.id)
        certified=state is not None and len(state["worlds"])==VERIFY_WORLDS and not state["revoked"]
        audit=not certified or state["since_audit"]>=AUDIT_PERIOD-1 or not np.isfinite(z).all()
        stat=dict(module=p.id,group_gene_count=len(p.keys),raw_reference_macs=rows*p.raw_macs,
                  raw_macs=rows*p.raw_macs if audit else 0,factored_macs=rows*p.factored_macs,
                  audit=audit,modular_issued=not audit)
        if audit:
            raw={k:self.genes[k].contribute(x[:,[pos[f] for f in self.genes[k].features]]) for k in p.keys}
            diffs=[float(np.max(np.abs(raw[k]-reconstructed[k]))) for k in p.keys]
            ok=all(math.isfinite(e) and e<=b for e,b in zip(diffs,p.bounds))
            g.update(raw);self._alias_stats["evaluated"]+=rows*len(p.keys)
            # Audit ALWAYS issues raw, even after certification. The future
            # receipt can revoke subsequent use without leaking to issue.
            self._module_pending=(p,ok,tuple(diffs),{**g,**reconstructed})
        else:
            g.update(reconstructed);self._alias_stats["reconstructed"]+=rows*len(p.keys)
            self._module_pending=(p,None,(),None)
        self._module_stats=stat
        return g,{f:x[:,i] for f,i in pos.items()}

    def observe(self,ticket,outcomes):
        # Validate before reading / committing any extra receipt.
        if ticket is not self.pending or set(outcomes)!=set(ticket.events):raise ValueError("unmatched module ticket")
        y=np.asarray([outcomes[e] for e in ticket.events],dtype=float)
        if y.shape!=ticket.predictions[0].shape or not np.isfinite(y).all():raise ValueError("invalid module outcome")
        aux=self._module_pending;checks=[];max_error=None;delta=None;ok=None
        if aux is not None:
            p,ok,diffs,alternative=aux
            if ok is not None:
                max_error=max(diffs) if all(math.isfinite(e) for e in diffs) else None
                for k,raw in zip(ticket.residents,ticket.predictions):
                    c=self.by_id[k]
                    if not set(c.genes)&set(p.keys):continue
                    shadow=c.predict(alternative)
                    error=float(np.max(np.abs(shadow-raw)))
                    a=float(np.mean((raw-y)**2));b=float(np.mean((shadow-y)**2))
                    good=(math.isfinite(error) and error<=CHART_TOL and math.isfinite(a) and math.isfinite(b)
                          and b-a<=REL_LOSS_TOL*max(a,1e-8)+1e-10)
                    ok=bool(ok and good)
                    checks.append(dict(chart=k,raw_loss=a if math.isfinite(a) else None,
                                       alternative_loss=b if math.isfinite(b) else None,
                                       max_error=error if math.isfinite(error) else None,passed=good))
                ok=bool(ok and checks)
                delta=max((v["alternative_loss"]-v["raw_loss"] for v in checks
                           if v["alternative_loss"] is not None and v["raw_loss"] is not None),default=None)
        r=super().observe(ticket,outcomes)
        transition=None
        if aux is not None:
            state=self.module_state.setdefault(p.id,dict(keys=p.keys,worlds=[],errors=[],deltas=[],checks=[],
                                                          revoked=False,audits=0,uses=0,since_audit=0,last=None))
            state["uses"]+=1;state["last"]=ticket.world
            if ok is None:state["since_audit"]+=1
            else:
                state["audits"]+=1;state["since_audit"]=0
                if not ok:
                    state["revoked"]=True;transition="revoked"
                elif len(state["worlds"])<VERIFY_WORLDS:
                    state["worlds"].append(ticket.world);state["errors"].append(max_error);state["deltas"].append(delta)
                    state["checks"].append(checks)
                    if len(state["worlds"])==VERIFY_WORLDS:transition="certified"
        r.update(module_work=self._module_stats,module_checks=checks,module_transition=transition,
                 abstraction_birth=bool(r["proposal"] and r["proposal"]["accepted"] and "abstraction" in r["proposal"]))
        self._module_pending=None;self._module_stats=None
        return r

    def checkpoint(self):
        if self.pending is not None or self._module_pending is not None:raise ValueError("live modular ticket")
        blob,h=super().checkpoint()
        payload=dict(version=1,base=json.loads(blob),execution=self.execution,transfer=self.transfer,
                     state=[[k,v] for k,v in sorted(self.module_state.items())])
        h=digest(payload);out=_json(dict(payload=payload,sha256=h))
        if len(out)>MAX_CHECKPOINT_BYTES:raise ValueError("module checkpoint budget")
        return out,h


def restore(blob,*,expected_digest,role_snapshot):
    if type(blob) is not bytes or len(blob)>MAX_CHECKPOINT_BYTES:raise ValueError("module checkpoint budget")
    env=json.loads(blob,object_pairs_hook=_unique,parse_constant=lambda v:(_ for _ in ()).throw(ValueError(v)))
    if type(env) is not dict or set(env)!={"payload","sha256"}:raise ValueError("module envelope")
    p=env["payload"];h=digest(p)
    if (type(p) is not dict or set(p)!={"version","base","execution","transfer","state"} or h!=expected_digest
            or h!=env["sha256"] or type(p["version"]) is not int or p["version"]!=1):raise ValueError("module scope")
    base=restore_homeostasis(_json(p["base"]),expected_digest=p["base"]["sha256"],role_snapshot=role_snapshot)
    m=ModularGenome.from_homeostasis(base,execution=p["execution"],transfer=p["transfer"])
    validate_births(m)
    if type(p["state"]) is not list or len(p["state"])>MAX_CERTIFICATES or (p["state"] and not m.execution):
        raise ValueError("module state budget")
    verified_worlds=set()
    for k,s in p["state"]:
        fields={"keys","worlds","errors","deltas","checks","revoked","audits","uses","since_audit","last"}
        if (k in m.module_state or type(s) is not dict or set(s)!=fields or type(s["keys"]) is not list
                or not 1<=len(s["keys"])<=2 or s["keys"]!=sorted(set(s["keys"]))
                or not set(s["keys"])<=set(m.genes)):raise ValueError("module scope")
        proof=m._proof(tuple(s["keys"]))
        if proof is None or k!=proof.id:raise ValueError("module content address")
        ws=s["worlds"];err=s["errors"];ds=s["deltas"]
        if (type(ws) is not list or len(ws)>VERIFY_WORLDS or len(set(ws))!=len(ws) or not set(ws)<=m.worlds
                or type(err) is not list or type(ds) is not list or len(err)!=len(ws) or len(ds)!=len(ws)
                or not all(type(v) in (float,int) and math.isfinite(v) and 0<=v<=max(proof.bounds) for v in err)
                or not all(type(v) in (float,int) and math.isfinite(v) for v in ds)
                or type(s["revoked"]) is not bool or any(type(s[a]) is not int for a in ("audits","uses","since_audit"))
                or not max(1,len(ws))<=s["audits"]<=s["uses"]<=m.home_cursor
                or not 0<=s["since_audit"]<=min(AUDIT_PERIOD-1,s["uses"]-s["audits"])
                or (len(ws)<VERIFY_WORLDS and not s["revoked"] and s["uses"]!=s["audits"])
                or (s["revoked"] and s["since_audit"]!=0) or s["last"] not in m.worlds):
            raise ValueError("module evidence")
        # The persisted paired witness must itself satisfy the same gate,
        # not just contain an arbitrary signed delta and a valid digest.
        if set(ws)&verified_worlds or type(s["checks"]) is not list or len(s["checks"])!=len(ws):
            raise ValueError("duplicate or missing module witness")
        for row,difference in zip(s["checks"],ds):
            if type(row) is not list or not 1<=len(row)<=2:raise ValueError("module paired witness")
            touched=set()
            for v in row:
                if (type(v) is not dict or set(v)!={"chart","raw_loss","alternative_loss","max_error","passed"}
                        or v["chart"] not in m.by_id or v["chart"] in touched
                        or not set(m.by_id[v["chart"]].genes)&set(proof.keys) or v["passed"] is not True
                        or not all(type(v[a]) in (float,int) and math.isfinite(v[a]) and v[a]>=0
                                   for a in ("raw_loss","alternative_loss","max_error"))
                        or v["max_error"]>CHART_TOL
                        or v["alternative_loss"]-v["raw_loss"]>REL_LOSS_TOL*max(v["raw_loss"],1e-8)+1e-10):
                    raise ValueError("invalid paired module witness")
                touched.add(v["chart"])
            if difference!=max(v["alternative_loss"]-v["raw_loss"] for v in row):
                raise ValueError("module paired delta")
        verified_worlds.update(ws)
        s["keys"]=tuple(s["keys"]);m.module_state[k]=s
    if sum(s["uses"] for s in m.module_state.values())>m.home_cursor:raise ValueError("module work history")
    if m.checkpoint()!=(blob,h):raise ValueError("noncanonical module checkpoint")
    return m
