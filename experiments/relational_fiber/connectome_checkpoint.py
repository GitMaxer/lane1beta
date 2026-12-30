"""RFC11 quiescent, versioned persistent memory, independent of trainer/native IO.

Explicit bounded JSON schema; no pickle, executable data, or model fitting
during restore. The caller supplies the exact trusted frozen operator bank
and seed expert via a fresh template. SHA256 detects corruption (not
authentication); caller may pin a digest and a minimum known revision.
"""
from collections import deque
from dataclasses import fields
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
import json
import math
import os
import tempfile
import numpy as np
from context_memory import ContextEngram, CellScore
from epistemic_geometry import SparseExpert, SparseHead, ExperienceRow, Score, TARGETS
from predictive_affordance import AffordanceSample, FEATURES, HEADS, _features
from emergent_roles import _frozen
from mission_foraging import PersistentContextLearner, OutcomeMemory

VERSION=1
MAX_BYTES=32*1024*1024
CONFIG=("parts","fit_every","tournament","min_edges","min_worlds","margin","min_gain","min_coverage",
        "max_experts","max_events","max_worlds","max_keys","max_receipts","max_feature_calls","max_fit_rows",
        "min_cells","confirmation","worst_cell","fit_balance","consolidate_after")
COUNTERS=("revision","regime","last_fit","fit_calls","fit_rows","feature_calls","expert_scores","operator_macs",
          "_last_support","context_births","context_recalls","context_switches","balance_dropped","fingerprint_ties",
          "evictions","verified_evictions","protected_saves")
OUTCOME_CONFIG=("max_worlds","max_receipts")


def _json(x):
    return json.dumps(x,ensure_ascii=True,allow_nan=False,sort_keys=True,separators=(",",":")).encode("ascii")


def _fail(condition,message="invalid checkpoint state"):
    if not condition:raise ValueError(message)


def _mapping(x,names):
    _fail(type(x) is dict and set(x)==set(names),"checkpoint schema mismatch")
    return x


def _list(x,maximum,exact=None):
    _fail(type(x) is list and len(x)<=maximum and (exact is None or len(x)==exact),"checkpoint list bound")
    return x


def _id(x):
    _fail(type(x) is str and 0<len(x)<=4096,"invalid identifier")
    return x


def _int(x,maximum=2**63-1,minimum=0):
    _fail(type(x) is int and minimum<=x<=maximum,"invalid integer")
    return x


def _number(x,lo=-math.inf,hi=math.inf):
    _fail(type(x) in (int,float) and math.isfinite(x) and lo<=x<=hi,"invalid numeric value")
    return float(x)


def _ids(x,maximum):
    arr=_list(x,maximum);out=set(_id(v) for v in arr)
    _fail(len(out)==len(arr),"duplicate identifier")
    return out


def _array(x,n):
    a=_frozen([_number(y) for y in _list(x,n,n)])
    return a


def _pair_map(x,maximum,keyfn,valfn):
    out={}
    for pair in _list(x,maximum):
        k,v=_list(pair,2,2);k=keyfn(k)
        _fail(k not in out,"duplicate table key")
        out[k]=valfn(v)
    return out


def _pairs(d):
    return [[list(k) if isinstance(k,tuple) else k,v] for k,v in d.items()]


def _config(L):
    return {k:list(getattr(L,k)) if k=="parts" else getattr(L,k) for k in CONFIG}


def _outconfig(M):
    return {**{k:getattr(M,k) for k in OUTCOME_CONFIG},"history":M.batches.maxlen}


def _cell(k,relations):
    r,c=_list(k,2,2);_fail(r in relations)
    return r,_int(c,2)


def _prior(k,relations):
    r,t=_list(k,2,2);_fail(r in relations and t in HEADS)
    return r,t


def _risk_key(k,relations):
    r,t,b,s=_list(k,4,4);_fail(r in relations and t in TARGETS and type(s) is bool)
    return r,t,_int(b,3),s


def _sample(row):
    s=row.sample
    return {"world":s.world,"scope":s.scope,"relation":s.relation,"source":s.source.tolist(),"cue":s.cue.tolist(),
            "available":int(s.available),"nominal":None if s.nominal is None else int(s.nominal),
            "return3":None if s.return3 is None else int(s.return3),"events":list(s.events),"features":row.features.tolist()}


def _head(h):
    return {k:getattr(h,k).tolist() for k in ("mean","scale","coeff","lower","upper")} | {
        "target":h.target,"relations":list(h.relations),"prior":h.prior,"bins":[list(v) for v in h.bins],
        "select_gain":h.select_gain,"cal_gain":h.cal_gain}


def _expert(e):
    return {"id":e.snapshot,"worlds":sorted(e.worlds),"events":sorted(e.events),
            "heads":[_head(h) for h in e.heads.values()]}


def _score(s):
    return [s.n,s.coverage,s.loss,s.prior_loss,sorted(s.cells),sorted(s.actions),s.positive]


def _cellscore(s):
    return [list(s.key),s.n,s.present,s.loss,s.prior_loss,s.positive]


def state_payload(L,M):
    """Only between fully finished worlds; preserve table insertion order."""
    _fail(type(L) is PersistentContextLearner and type(M) is OutcomeMemory,"unsupported learner type")
    _fail(L._pending is None and M.pending is None,"checkpoint requires closed world")
    seed=L.experts[L.seed]
    _fail(M.worlds==L.worlds-set(seed.worlds) and len(M.batches)==min(L.revision,M.batches.maxlen),
          "learner and outcome memory not at same committed boundary")
    return {"bank":L.bank.snapshot,"seed":L.seed,"config":_config(L),"outcome_config":_outconfig(M),
        "counters":{k:getattr(L,k) for k in COUNTERS},"active":L.active,"last_context":L.last_context,"last_reason":L.last_reason,
        "experts":[{"id":i,"seed":True} if i==L.seed else _expert(e) for i,e in L.experts.items()],
        "last_used":_pairs(L.last_used),"streak":_pairs(L.streak),"priors":_pairs(L.priors),
        "seen":sorted(L.seen),"worlds":sorted(L.worlds),
        "rows":[[_sample(r) for r in b] for b in L.rows],
        "history":[[i,[_score(s) for s in h]] for i,h in L.history.items()],
        "balanced":[[i,[[_cellscore(s) for s in b] for b in h]] for i,h in L.balanced.items()],
        "contexts":[[i,{"means":_pairs(c.means),"counts":_pairs(c.counts),"updates":c.updates}] for i,c in L.contexts.items()],
        "outcome_worlds":sorted(M.worlds),
        "outcome_batches":[[sorted(cells),_pairs(loss),outcome] for cells,loss,outcome in M.batches]}


def checkpoint_bytes(L,M):
    p=state_payload(L,M);raw=_json(p);digest=sha256(raw).hexdigest()
    data=_json({"version":VERSION,"sha256":digest,"payload":p})
    _fail(len(data)<=MAX_BYTES,"checkpoint exceeds byte budget")
    return data,digest


def save_checkpoint(path,L,M):
    """Atomic replacement in same directory after flush/fsync of the file."""
    blob,digest=checkpoint_bytes(L,M);path=Path(path);tmp=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix=".connectome-",suffix=".tmp",delete=False) as f:
            tmp=Path(f.name);f.write(blob);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path);tmp=None
        if os.name=="posix":
            fd=os.open(path.parent,os.O_RDONLY)
            try:os.fsync(fd)
            finally:os.close(fd)
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)
    return digest,len(blob)


def _unique_pairs(pairs):
    out={}
    for k,v in pairs:
        if k in out:raise ValueError("duplicate JSON key")
        out[k]=v
    return out


def _bad_constant(value):
    raise ValueError("nonfinite JSON constant")


def _decode(blob,expected_digest,max_bytes):
    _fail(type(blob) is bytes and 0<len(blob)<=max_bytes<=MAX_BYTES,"checkpoint byte bound")
    try:
        env=json.loads(blob,object_pairs_hook=_unique_pairs,parse_constant=_bad_constant)
    except (UnicodeError,TypeError,RecursionError,ValueError) as e:
        raise ValueError("malformed checkpoint") from e
    _mapping(env,("version","sha256","payload"))
    _fail(type(env["version"]) is int and env["version"]==VERSION,"unsupported checkpoint version")
    try:digest=sha256(_json(env["payload"])).hexdigest()
    except (ValueError,TypeError,RecursionError) as e:raise ValueError("invalid canonical payload") from e
    _fail(env["sha256"]==digest and (expected_digest is None or expected_digest==digest),"checkpoint digest mismatch")
    return env["payload"],digest


def _restore_head(x,relations):
    _mapping(x,("target","relations","mean","scale","coeff","lower","upper","prior","bins","select_gain","cal_gain"))
    t=x["target"];_fail(t in TARGETS and x["relations"]==list(relations),"head relation/target mismatch")
    n=6+len(relations)-1
    mu,sd,coef,lo,hi=(_array(x[k],n+(k=="coeff")) for k in ("mean","scale","coeff","lower","upper"))
    _fail(np.all(sd>0) and np.all(lo<=hi) and np.all(mu>=lo-1e-10) and np.all(mu<=hi+1e-10),"invalid head geometry")
    bins=[]
    for row in _list(x["bins"],5,5):
        count,worlds,avg=_list(row,3,3);count=_int(count);worlds=_int(worlds,count)
        _fail((count==0)==(worlds==0));bins.append((count,worlds,_number(avg,0,1)))
    return SparseHead(t,relations,mu,sd,coef,lo,hi,_number(x["prior"],0,1),tuple(bins),
                      _number(x["select_gain"],.025,1),_number(x["cal_gain"],.025,1))


def _restore_expert(x,L,relations):
    _mapping(x,("id","worlds","events","heads"))
    worlds=frozenset(_ids(x["worlds"],L.max_worlds));events=frozenset(_ids(x["events"],L.max_events))
    _fail(worlds and events and worlds<=(L.worlds-set(L.experts[L.seed].worlds)) and events<=L.seen
          and not events.intersection(L.bank.seen_events) and not events.intersection(L.experts[L.seed].event_ids),
          "expert receipt provenance")
    heads={}
    for q in _list(x["heads"],len(TARGETS)):
        h=_restore_head(q,relations);_fail(h.target not in heads);heads[h.target]=h
    _fail("nominal" in heads,"missing nominal head")
    # RFC08 fit_sparse is called with exactly these defaults by RFC09/10.
    payload=sha256(repr((L.bank.snapshot,sorted(events),sorted(worlds),(48,20,20),.025,.06)).encode())
    for k,h in sorted(heads.items()):
        payload.update(repr((k,h.relations,h.prior,h.bins,h.select_gain,h.cal_gain)).encode())
        for a in (h.mean,h.scale,h.coeff,h.lower,h.upper):payload.update(a.tobytes())
    ident=payload.hexdigest();_fail(x["id"]==ident,"sparse expert content identity mismatch")
    return SparseExpert(L.bank.snapshot,ident,MappingProxyType(heads),worlds,events)


def _restore_row(x,L,relations,used):
    _mapping(x,("world","scope","relation","source","cue","available","nominal","return3","events","features"))
    w=_id(x["world"]);scope=_id(x["scope"]);r=x["relation"];_fail(r in relations and w in L.worlds and w not in L.experts[L.seed].worlds)
    ev=tuple(_id(v) for v in _list(x["events"],1,1))
    _fail(set(ev)<=L.seen and not used.intersection(ev) and not set(ev).intersection(L.experts[L.seed].event_ids)
          and not set(ev).intersection(L.bank.seen_events),"replayed or foreign row")
    used.update(ev);src=_array(x["source"],L.bank.dim);cue=_array(x["cue"],L.bank.dim)
    a=_int(x["available"],1);nom=None if x["nominal"] is None else _int(x["nominal"],a)
    _fail(x["return3"] is None,"unexpected recovery label")
    ft=_array(x["features"],FEATURES)
    _fail(np.array_equal(ft,_features(L.bank,r,src,cue)),"row geometry mismatch")
    return ExperienceRow(AffordanceSample(L.bank.snapshot,w,scope,r,src,cue,a,nom,None,ev),ft)


def _restore_score(x,L,relations):
    n,c,loss,prior,cells,actions,pos=_list(x,7,7);n=_int(n,L.max_receipts)
    cs=frozenset(_int(v,2) for v in _list(cells,3));ac=frozenset(_ids(actions,len(relations)))
    _fail(ac<=set(relations) and len(cells)==len(cs))
    return Score(n,_number(c,0,1),_number(loss,0,1),_number(prior,0,1),cs,ac,_int(pos,n))


def _restore_cellscore(x,L,relations):
    k,n,p,a,b,pos=_list(x,6,6);n=_int(n,L.max_receipts,1)
    return CellScore(_cell(k,relations),n,_int(p,n),_number(a,0,1),_number(b,0,1),_int(pos,n))


def restore_bytes(blob,template,outcome_template,*,expected_digest=None,min_revision=0,max_bytes=MAX_BYTES):
    """Return fresh objects transactionally; never mutate caller templates."""
    _fail(type(template) is PersistentContextLearner and type(outcome_template) is OutcomeMemory
          and template.revision==0 and template._pending is None and not outcome_template.worlds
          and outcome_template.pending is None,"fresh trusted restore templates required")
    _int(min_revision);_int(max_bytes,MAX_BYTES,1)
    p,digest=_decode(blob,expected_digest,max_bytes)
    _mapping(p,("bank","seed","config","outcome_config","counters","active","last_context","last_reason","experts",
                "last_used","streak","priors","seen","worlds","rows","history","balanced","contexts","outcome_worlds","outcome_batches"))
    _fail(p["bank"]==template.bank.snapshot and p["seed"]==template.seed
          and _json(p["config"])==_json(_config(template)) and _json(p["outcome_config"])==_json(_outconfig(outcome_template)),
          "checkpoint geometry, seed or policy mismatch")
    L=PersistentContextLearner(template.bank,template.experts[template.seed],**_config(template))
    # Restore constructor's tuple contract (JSON config itself is a list).
    L.parts=tuple(L.parts)
    M=OutcomeMemory(**_outconfig(outcome_template));relations=tuple(L.bank.relations)
    ct=_mapping(p["counters"],COUNTERS)
    for k in COUNTERS:setattr(L,k,_int(ct[k]))
    _fail(min_revision<=L.revision<=L.max_worlds and max(L._last_support,L.last_fit,L.regime)<=L.revision,
          "rollback or invalid revision")
    seed=L.experts[L.seed];L.seen=_ids(p["seen"],L.max_events);L.worlds=_ids(p["worlds"],L.max_worlds)
    _fail(set(seed.event_ids)<=L.seen and set(seed.worlds)<=L.worlds and len(L.worlds)==len(seed.worlds)+L.revision
          and not (L.seen-set(seed.event_ids)).intersection(L.bank.seen_events),"invalid replay memory")
    experts={}
    for x in _list(p["experts"],L.max_experts):
        _fail(type(x) is dict and "id" in x);i=_id(x["id"]);_fail(i not in experts)
        if i==L.seed:
            _mapping(x,("id","seed"));_fail(x["seed"] is True);experts[i]=seed
        else:experts[i]=_restore_expert(x,L,relations)
    _fail(L.seed in experts and next(iter(experts))==L.seed,"seed expert missing")
    L.experts=experts;ids=set(experts);L.active=p["active"]
    _fail(L.active is None or isinstance(L.active,str) and L.active in ids,"unknown active expert")
    L.last_context=None if p["last_context"] is None else _id(p["last_context"])
    L.last_reason=_id(p["last_reason"])
    L.last_used=_pair_map(p["last_used"],L.max_experts,_id,lambda x:_int(x,L.revision))
    L.streak=_pair_map(p["streak"],L.max_experts,_id,lambda x:_int(x,L.revision))
    L.priors=_pair_map(p["priors"],len(relations)*len(HEADS),lambda k:_prior(k,relations),lambda x:_number(x,0,1))
    _fail(set(seed.heads)<=set(L.priors),"seed prior missing")
    used=set();row_worlds=set()
    for b in _list(p["rows"],sum(L.parts),min(L.revision,sum(L.parts))):
        rows=tuple(_restore_row(r,L,relations,used) for r in _list(b,L.max_receipts))
        worlds={r.sample.world for r in rows}
        _fail(len(worlds)<=1 and not row_worlds.intersection(worlds),"replay world grouping")
        row_worlds.update(worlds);L.rows.append(rows)
    def score_batch(x):
        b=tuple(_restore_cellscore(q,L,relations) for q in _list(x,len(relations)*3))
        _fail(len({q.key for q in b})==len(b) and sum(q.n for q in b)<=L.max_receipts)
        return b
    L.history=_pair_map(p["history"],L.max_experts,_id,lambda h:deque((_restore_score(x,L,relations) for x in _list(h,L.tournament)),maxlen=L.tournament))
    L.balanced=_pair_map(p["balanced"],L.max_experts,_id,lambda h:deque((score_batch(x) for x in _list(h,L.tournament)),maxlen=L.tournament))
    def context(x):
        _mapping(x,("means","counts","updates"));n=_int(x["updates"],L.revision)
        means=_pair_map(x["means"],len(relations)*3,lambda k:_cell(k,relations),lambda v:_number(v,0,1))
        counts=_pair_map(x["counts"],len(relations)*3,lambda k:_cell(k,relations),lambda v:_int(v,min(n,255),1))
        _fail(set(means)==set(counts));return ContextEngram(means,counts,n)
    L.contexts=_pair_map(p["contexts"],L.max_experts,_id,context)
    _fail(all(set(d)==ids for d in (L.last_used,L.streak,L.history,L.balanced,L.contexts)),"expert state table mismatch")
    for i in ids:
        _fail(len(L.history[i])==len(L.balanced[i]),"tournament history mismatch")
        for a,b in zip(L.history[i],L.balanced[i]):
            _fail(a.n==sum(q.n for q in b) and a.positive==sum(q.positive for q in b)
                  and a.cells==frozenset(q.key[1] for q in b) and a.actions==frozenset(q.key[0] for q in b),"score grouping mismatch")
    L.last_balanced=L._ready(L.balanced[L.active]) if L.active is not None else None
    M.worlds=_ids(p["outcome_worlds"],M.max_worlds)
    _fail(M.worlds==L.worlds-set(seed.worlds),"outcome world mismatch")
    for row in _list(p["outcome_batches"],M.batches.maxlen,min(L.revision,M.batches.maxlen)):
        cells,loss,outcome=_list(row,3,3)
        c=frozenset(_cell(x,relations) for x in _list(cells,len(relations)*3));_fail(len(c)==len(cells))
        res=_pair_map(loss,len(relations)*len(TARGETS)*8,lambda k:_risk_key(k,relations),lambda v:_number(v,-1,1))
        M.batches.append((c,res,None if outcome is None else _int(outcome,1)))
    # Canonical roundtrip must preserve every persisted value and ordering
    # (including the ordered sparse bank) exactly. No silent normalization.
    _fail(sha256(_json(state_payload(L,M))).hexdigest()==digest,"noncanonical state or restore mismatch")
    return L,M,digest


def load_checkpoint(path,template,outcome_template,**kwargs):
    maximum=kwargs.get("max_bytes",MAX_BYTES);_int(maximum,MAX_BYTES,1)
    with open(path,"rb") as f:blob=f.read(maximum+1)
    return restore_bytes(blob,template,outcome_template,**kwargs)
