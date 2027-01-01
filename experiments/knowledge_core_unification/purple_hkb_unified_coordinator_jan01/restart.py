"""One authoritative source checkpoint; optional view candidates never execute.

Restart selects an externally trusted checkpoint *version*, not live freshness.
Only a fresh explicit independent calibration can issue new domain capabilities.
Pending geometry may be recovered without a second source mutation; historical
refused domains are not admitted automatically. No duplicated source journal.
"""
from dataclasses import dataclass
from hashlib import sha256
import math
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import encode,decode,keys,require
from experiments.knowledge_core_unification.purple_hkb_checkpoint_jan01.checkpoint import digest,hexsha,Capture,LIMIT
from experiments.knowledge_core_unification.purple_hkb_persistent_sole_jan01.checkpoint import capture as body_capture,restore as body_restore
from experiments.knowledge_core_unification.purple_hkb_same_owner_tape_jan01.observer import Observer
from experiments.knowledge_core_unification.purple_hkb_one_owner_domains_jan01.gate import OneOwnerDomains
from experiments.knowledge_core_unification.purple_hkb_packed_domains_jan01.domains import D,WIRE,ZERO,Handle,State,assess,operator,stamps,row_at,bytes_table
from experiments.knowledge_core_unification.purple_hkb_packed_domains_jan01.packed import PackedBank,MAX_EDITS
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.models import Spec,SHAPE,BYTE_CAP,tt_shapes
from experiments.knowledge_core_unification.purple_hkb_unified_carrier_jan01.bridge import issue_read
from coordinator import Coordinator
from carrier29 import CarrierAdapter
from public29 import FactorPublic
from sole_deep import SoleSurface

SCHEMA='purple.one-owner-multi-view-checkpoint.v1'
BOUND=LIMIT+(1<<20)

def model_wire(m):
    require(type(m)is PackedBank and type(m.base)is Spec and m.base.family=='tt' and m.base.shape==SHAPE and not m.proved and m.base_receipt==b'','local packed domain model')
    return dict(rank=m.base.rank,cores=[b.hex()for b in m.base.blobs],records=m.records.hex(),n=m.n)

def model_load(v):
    keys(v,'rank cores records n')
    r=v['rank'];require(type(r)is int and 1<=r<=8 and type(v['cores'])is list and len(v['cores'])==len(SHAPE),'bounded TT rank')
    require(type(v['n'])is int and 0<=v['n']<=MAX_EDITS and type(v['records'])is str and len(v['records'])<=2*BYTE_CAP,'bounded edits')
    bs=[]
    for s,x in zip(tt_shapes(SHAPE,r),v['cores'],strict=True):
        require(type(x)is str and len(x)==16*math.prod(s),'exact core length')
        b=bytes.fromhex(x);require(b.hex()==x and np.isfinite(np.frombuffer(b,dtype='<f8')).all(),'canonical finite core')
        bs.append(b)
    m=PackedBank(Spec('tt',SHAPE,r,tuple(bs)),bytes.fromhex(v['records']),v['n'],b'',False)
    require(model_wire(m)==v and len(m.packed())<=BYTE_CAP,'canonical model budget');m.bank()
    return m

def source_cut(b):
    return (b.owner._atlas._state.seal.hex(),len(b.owner._journal),b._state()[0],digest(b.owner.dumps()))

def capture(c,*,pending_operations=()):
    require(type(c)is Coordinator,'exact unified coordinator')
    st=c.current_source();cut=source_cut(c.body);g=c.domains
    require(g.state_admitted() and g.actual.tape is not None and g.actual.tape.current() and g.state.token is g.actual.tape.token,'retired domain is not a checkpoint candidate')
    require(not c.factor.retired and c.factor._current_authority()==st,'retired factor is not a checkpoint candidate')
    if st[1]is not None:
        require(g.current() and all(h.current()for h in g.state.handles if h is not None),'stale active domain')
        c.factor.a.current()
    s=body_capture(c.body,pending_operations=pending_operations)
    f=c.factor;v=dict(version=SCHEMA,body=decode(s.raw,LIMIT),body_sha=s.sha256,source_cut=cut,
        factor=dict(tag=f.a.tag,width=f.a.access_width,theta_sha=f.a.theta_sha,solver=f.solver,max_score_cells=f.max_score_cells),
        domain=dict(model=model_wire(g.state.model),table=g.state.table.hex(),pending=g.pending,
                    active=g.active(),groups_sha=digest(encode(g.state.groups))))
    raw=encode(v);require(len(raw)<=BOUND and c.current_source()==st and source_cut(c.body)==cut and g.state_admitted(),'changed combined checkpoint cut')
    return Capture(raw,digest(raw),st[0],st[1]is None)

@dataclass(frozen=True,slots=True)
class Prepared:
    body:object
    _cut:tuple
    _factor:bytes
    _domain:bytes
    _theta:bytes
    _used:bool=False
    def _current(self):
        require(not self._used and source_cut(self.body)==self._cut,'changed or consumed checkpoint candidate')
    def factual_read(self,packet):
        self._current();return issue_read(self.body,packet)
    def resume(self,*,budget):
        self._current();n=len(self.body.owner._journal);z=self.body.resume(budget=budget)
        require(len(self.body.owner._journal)==n and source_cut(self.body)==self._cut,'resume changed authoritative source')
        return z
    def admit(self):
        self._current();b=self.body;require(b._state()[1]is not None,'geometry pending, no optional views')
        # Cold reconstruct actual tape and per-domain source stamp. No
        # serialized training data/target labels nor prior handles imported.
        obs=Observer(b);require(obs.status().law_ready,'current actual tape');t=obs.tape
        data,groups=t.arrays(8);proofs=stamps(t)
        v=decode(self._domain,1<<20);keys(v,'model table pending active groups_sha')
        require(v['groups_sha']==digest(encode(groups)),'current actual feature group roster mismatch')
        m=model_load(v['model']);table=bytes.fromhex(v['table'])
        require(len(table)==D*WIRE.size and table.hex()==v['table'] and type(v['pending'])is int and 0<=v['pending']<1<<D,'domain table schema')
        active=tuple(v['active']);require(all(type(i)is int and 0<=i<D for i in active)and tuple(sorted(set(active)))==active,'canonical active roster')
        g=object.__new__(OneOwnerDomains);g.actual=obs;g.owner_id=b.owner._owner;g.pending=v['pending'];g._admission=None
        rows=[];hs=[]
        for i in range(D):
            r=row_at(table,i)
            require(r[1] in (0,1) and bool(r[1])==(i in active) and proofs[i]==r[6] and 0<=r[0]<(1<<32)-1,'source/domain proof mismatch')
            if i in active:
                require(not(g.pending&(1<<i)),'active domain marked pending')
                a=assess(m,data,i);require(a['ok'] and a['fit']==r[2] and a['cal']==r[3] and a['mae']==r[4] and a['max']==r[5] and operator(m,i)==r[7],'independent current calibration/operator proof mismatch')
                rows.append((r[0]+1,*r[1:]));hs.append(Handle(g,i,r[0]+1))
            else:
                require(r[7]==ZERO,'inactive domain cannot carry qualified operator proof')
                rows.append(r);hs.append(None)
        g.state=State(m,bytes_table(rows),tuple(hs),groups,t.token);g._seal()
        require(g.current()and g.size()<=BYTE_CAP and all(h.current()for h in hs if h is not None),'fresh domain admission failed')
        f=decode(self._factor,4096);surface=SoleSurface(b)
        fac=FactorPublic(CarrierAdapter(dict(body=surface,tag=f['tag'],width=f['width']),decode(self._theta,1<<20)),f['solver'],f['max_score_cells'])
        require(fac.a.theta_sha==f['theta_sha'] and source_cut(b)==self._cut,'factor policy or source changed')
        c=Coordinator(b,g,fac);object.__setattr__(self,'_used',True)
        return c

def prepare(raw,*,expected_sha256,theta):
    require(type(raw)is bytes and 0<len(raw)<=BOUND and hexsha(expected_sha256)and digest(raw)==expected_sha256,'trusted external combined checkpoint pin')
    v=decode(raw,BOUND);keys(v,'version body body_sha source_cut factor domain')
    require(v['version']==SCHEMA and encode(v)==raw,'canonical checkpoint')
    f=v['factor'];keys(f,'tag width theta_sha solver max_score_cells')
    require(type(f['tag'])is str and 0<len(f['tag'])<=128 and f['width']in (256,512) and type(theta)is dict and digest(encode(theta))==f['theta_sha'],'explicit frozen factor policy pin')
    b=body_restore(encode(v['body']),expected_sha256=v['body_sha'])
    cut=source_cut(b);require(encode(cut)==encode(v['source_cut']),'combined authoritative cut mismatch')
    return Prepared(b,cut,encode(f),encode(v['domain']),encode(theta))
