"""HMCE2 source/calibration replay audit, diagnostic only.

Declared groups do not prove independent observations. Exact raw duplication
across groups/splits is conservatively refused by the optional strict builder.
Feature equality is reported separately: distinct raw unit/time representations
can intentionally map to equal coordinates, so it is not raw identity proof.
"""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from multimodal import Record,TypingCore
def need(ok,msg):
    if not ok:raise ValueError(msg)
@dataclass(frozen=True)
class Overlap:
    rows:int
    modalities:int
    exact_raw_cross_group:tuple
    exact_raw_cross_split:tuple
    feature_cross_group:tuple
    feature_cross_split:tuple
    declared_independence_authenticated:bool=False
    execution_permitted:bool=False
def _cross(bank,axis):
    # Store only compact alias class fingerprints and source IDs. A feature
    # class can span multiple records but must not be interpreted as identity.
    out=[]
    for pin,refs in bank.items():
        if len({r[axis]for r in refs})>1:
            out.append((pin,tuple(sorted(refs))))
    return tuple(sorted(out))
def audit(records,cap=8192):
    need(type(cap)is int and 1<=cap<=65536,'fixed bounded evidence capacity')
    need(type(records) in (tuple,list) and 1<=len(records)<=cap,'bounded concrete observation inventory')
    raw={};feat={};ids=set();groups={};mods=set()
    for r in records:
        need(type(r)is Record,'exact source observation record')
        r.validate();need(r.source not in ids and r.revision==0,'unique initial source observation')
        ids.add(r.source);need(groups.setdefault(r.group,r.split)==r.split,'declared group split leakage')
        mod,x=r.view.feature();mods.add(mod)
        need(type(x)is np.ndarray and x.shape==(64,) and np.isfinite(x).all(),'actual source feature geometry')
        # Include modality so incompatible units/charts cannot create false
        # cross-chart equality. Preserve signed zero and exact float64 bytes.
        b=np.ascontiguousarray(x,dtype='<f8').tobytes();f=sha256(mod.encode()+b'\0'+b).hexdigest()
        entry=(r.source,r.group,r.split)
        raw.setdefault(r.view.pin,[]).append(entry);feat.setdefault(f,[]).append(entry)
    return Overlap(len(records),len(mods),_cross(raw,1),_cross(raw,2),_cross(feat,1),_cross(feat,2))
def strict_initial(records,*,mode='adaptive',cap=8192,require_disjoint_features=False):
    """Build original chart only after strict replay audit, never grant facts.
    Geometry-disjoint qualification is a separate choice, not source identity.
    The returned native TypingCore is experimental; later observe/retract need
    a new independent whole inventory audit before renewing this qualification.
    """
    need(type(require_disjoint_features)is bool,'explicit geometry policy')
    result=audit(records,cap)
    need(not result.exact_raw_cross_group and not result.exact_raw_cross_split,'exact repeated raw view across declared independent groups')
    if require_disjoint_features:need(not result.feature_cross_split,'exact feature replay across fit/select/cal')
    model=TypingCore(tuple(records),mode=mode,cap=cap)
    return model,result
