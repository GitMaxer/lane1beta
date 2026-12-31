"""Current HKB archive and source-chart gateway for bounded historical physical projection."""
from __future__ import annotations
from dataclasses import dataclass
from threading import RLock
import numpy as np
from ..y276.bank import canonical,digest
from ..y291.qualified_archive import Archive
from ..y297.chart import Chart
from ..y304.ladder import Ladder,nested

@dataclass(frozen=True,slots=True)
class ProjectionRead:
    values:np.ndarray
    assigned_ranks:np.ndarray
    numeric_bounds:np.ndarray
    tolerance:float
    new_fact_authority:bool=False

@dataclass(frozen=True,slots=True)
class Ticket:
    root:str
    inner:object

class Gateway:
    """Experimental wrapper over local source registries, no autonomous writer.

    Physical provenance comes from externally independently audited archive
    receipts. Mathematical certificate concerns FP64 projection of an actual
    paired raw state, not the native FP32 rounding or a new factual witness.
    """
    def __init__(self,archive,archive_plan,chart,chart_plan,base_observations,W):
        if not isinstance(archive,Archive) or not isinstance(chart,Chart):raise ValueError('qualified archive/chart')
        if archive._body is not chart._body or archive._native!=chart._owner or archive._memory.generation!=chart._memory.generation or archive._memory.epoch!=chart._memory.epoch:raise ValueError('foreign source/native scope')
        w=np.asarray(W,float)
        if w.ndim!=2 or w.shape[0]!=chart.base.shape[0] or w.shape[1]!=256 or not np.isfinite(w).all() or not np.array_equal(w,w.astype('<f4').astype(float)) or digest(w.astype('<f4').tobytes())!=archive._encoder:raise ValueError('actual native encoder bytes')
        self._archive=archive;self._archive_plan=archive_plan;self._chart=chart;self._chart_plan=chart_plan;self._lock=RLock();self._issued={};self._check()
        # Verify the original physical observations used by fixed base, not only caller labels.
        early={}
        with chart._lock:
            for k,proof,pins,physical,x in base_observations:
                k=tuple(k);e=chart._bases.get(k);a=np.asarray(x,dtype='<f8')
                if k in early or e is None or e['proof']!=proof or e['physical']!=physical or e['rows']!=digest(a.tobytes()):raise ValueError('base source receipt mismatch')
                # Capture pins must also agree with the exact active source witness.
                from ..y286.bridge import qualified
                p,v=qualified(chart._memory,k)
                if p!=proof or canonical(v)!=canonical(pins):raise ValueError('base evidence changed')
                early[k]=a
            if set(early)!=set(chart._bases):raise ValueError('incomplete independent base evidence')
            late=[]
            for k,e in sorted(chart._entries.items()):
                if e['active']:
                    if digest(e['values'].tobytes())!=e['pin']:raise ValueError('innovation evidence altered')
                    late.append(e['values'])
            if not late:raise ValueError('no active event chart')
            Q=np.column_stack([chart_plan.base,chart_plan.innovation]);bases=nested(Q,np.vstack([*early.values(),*late]));self._rank_ladder=Ladder(bases,w)
        self._check()
        self._root=digest(canonical([archive_plan.root,archive_plan.generation,archive_plan.epoch,chart_plan.root,chart_plan.generation,chart_plan.epoch,self._rank_ladder._root]))
    def _check(self):
        self._archive.read((),self._archive_plan)
        self._chart.encode(np.empty((0,self._chart.base.shape[0])),self._chart_plan)
        if self._archive._memory.generation!=self._chart._memory.generation or self._archive._body is not self._chart._body:raise ValueError('source generations differ')
    def prepare(self,requests,tolerance):
        with self._lock:
            self._check();rows=[]
            requests=tuple(requests)
            if not requests:raise ValueError('empty historical pair request')
            batch=[]
            with self._archive._lock:
                for key,minus,plus,tick in requests:
                    k=tuple(key);e=self._archive._entries.get(k)
                    if e is None or not e['active'] or minus==plus or minus not in e['records'] or plus not in e['records']:raise ValueError('absent pair/source')
                    a=e['records'][minus]['meta'];b=e['records'][plus]['meta']
                    if a.get('sign')!=-1 or b.get('sign')!=1 or canonical({n:v for n,v in a.items() if n!='sign'})!=canonical({n:v for n,v in b.items() if n!='sign'}):raise ValueError('mismatched physical pair')
                    batch.extend([(k,minus,tick),(k,plus,tick)])
                read=self._archive.read(batch,self._archive_plan)
            for a,b in zip(read[::2],read[1::2],strict=True):
                if a.kind!='zonal_observation' or b.kind!='zonal_observation':raise ValueError('no matched actual zonal event')
                rows.append((b.raw.astype(float)-a.raw.astype(float))/2)
            p=self._rank_ladder.prepare(np.stack(rows),tolerance);self._check()
            t=Ticket(self._root,p);self._issued[id(t)]=t
            if len(self._issued)>64:self._issued.pop(next(iter(self._issued)))
            return t
    def read(self,ticket):
        with self._lock:
            self._check()
            if type(ticket) is not Ticket or ticket.root!=self._root or self._issued.get(id(ticket)) is not ticket:raise ValueError('stale or foreign read ticket')
            p=ticket.inner;y=self._rank_ladder.read(p);self._check()
            y.flags.writeable=False
            return ProjectionRead(y,p.rank,p.bound,p.atol)
