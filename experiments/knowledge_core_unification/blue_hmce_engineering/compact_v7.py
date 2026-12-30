"""G5b compact exact V7 source/teacher panel and source-only direction seam.
No native owner constructed, no output read or token lookup in candidate.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
from collections import Counter,defaultdict
from itertools import product
import math,copy
import numpy as np
from crossed_v7 import Source,source,parse,pair_group,core_key,relation_key,source_family,observed_components,teacher,observations,CoreGeometry,certificate
from typed_geometry import code,unit,require,sha,canon,vector_sha
from trajectory_v6 import TrajectoryLayout

LO=(0,0,0);HI=(1,1,1)
PAIRS={'fit':((0,1),(2,3)),'cal':((8,9),(10,11))}
def compact_inventory(task='kind'):
    """48 train, 32 held, all Dawn, exact role×query 2×2 within each episode.
    Task visible kind, or badge transfer protocol where teachers are separately gated.
    """
    require(task in ('kind','badge'),'compact task')
    rows=[]
    for split,pairs in PAIRS.items():
        for pair in pairs:
            for states in ((LO,LO),(HI,HI),(LO,HI)):
                for ori,query in product(range(2),repeat=2):
                    rows.append(source(pair,ori,0,states,query,task,0,split,'train',0))
    def add(pair,states,category,template=0,override=None):
        for ori,query in product(range(2),repeat=2):
            rows.append(source(pair,ori,0,states,query,task,template,'heldout',category,-1,override))
    for pair in ((0,1),(8,9)):
        add(pair,(LO,HI),'known_relation_paraphrase',1)
        add(pair,(HI,LO),'new_fact_composition')
    for pair in ((0,2),(8,10)):add(pair,(LO,HI),'new_ordered_role_pair')
    add((0,1),(LO,HI),'new_verified_attribute_kind',override={0:(3,'stone','smooth')})
    add((16,17),(LO,HI),'unknown_ref_geometry')
    require(len(rows)==80 and len({s.raw for s in rows})==80,'compact exact cohort')
    return tuple(rows)

def gate_key(src_or_raw):
    raw=src_or_raw if type(src_or_raw)is bytes else src_or_raw.raw
    f=parse(raw)
    if f is None:return None
    # Actual literal role/facet query markers only; no response field or requested target.
    facet='identity'if f.property_marker is None else f.property_marker.text(raw)
    return ('V7.core+query.v1',relation_key(raw),f.query_marker.text(raw),facet)

def compact_certificate(task='kind'):
    rows=compact_inventory(task)
    c=certificate(rows)
    train=[s for s in rows if s.split in ('fit','cal')];held=[s for s in rows if s.split=='heldout']
    keys={gate_key(s)for s in train}
    known={k:sum(gate_key(s)in keys for s in held if s.category==k)for k in sorted({s.category for s in held})}
    assert known=={'known_relation_paraphrase':8,'new_fact_composition':0,'new_ordered_role_pair':0,'new_verified_attribute_kind':0,'unknown_ref_geometry':0}
    c['gate_key_known_counts']=known
    c['teacher_balance']={k:dict(Counter(teacher(s.raw,unknown_ref=s.category=='unknown_ref_geometry').response or '<no_target>' for s in rows if s.category==k))
                           for k in sorted({s.category for s in rows})}
    c['train_teacher_by_split']={k:dict(Counter(teacher(s.raw).response or '<no_target>' for s in rows if s.split==k))for k in ('fit','cal')}
    return c

BADGES={'R00':'amber','R01':'pink','R02':'silver','R03':'gold','R08':'orange','R09':'green','R10':'purple','R11':'blue'}
def badge_component_plan():
    """Direct ref-only learning prerequisite; teacher-only arbitrary labels, not candidate data.
    Native runner must measure exact first token+learned EOS on independent held direct prompt
    for each ref. Merely training these labels is not qualification.
    """
    direct=[]
    for ref,badge in BADGES.items():
        for split,template in [('train',0),('train',1),('held_direct',2),('held_direct',3)]:
            prompt=(f'Reference {ref}. Report the badge color.'if template==0 else f'Record {ref}. Give the badge color.'if template==1 else
                    f'Identify badge color for {ref}.'if template==2 else f'For {ref}, state the badge color.')
            require(badge not in prompt,'hidden arbitrary label absent')
            direct.append(dict(ref=ref,source_id='badge-direct-'+sha(prompt.encode())[:24],raw=prompt,raw_sha=sha(prompt.encode()),split=split,
                               teacher_only_response=badge,required='exact full free response + learned EOS; eventful; no teacher prefix'))
    return dict(scope='prospective only, no learned badge evidence',rows=direct,known_ref_count=len(BADGES),
                relation_sources=[dict(source=s.source_id,raw=s.prompt,source_split=s.split,category=s.category,teacher_without_prior=teacher(s.raw,unknown_ref=s.category=='unknown_ref_geometry').__dict__)
                                  for s in compact_inventory('badge')],
                prerequisite='Each queried known ref must pass both independent held_direct free exact badge+EOS tests after direct ref-only training; record native owner/seed/source/read/response receipt SHA. Supply qualified_badges only from this evidence. Failed refs separate diagnostic, unknown refs no label. Candidate never reads mapping.')

@dataclass(frozen=True)
class DirectionReceipt:
    direction_bytes:bytes|None
    raw_geometry_bytes:bytes|None
    property_residual_bytes:bytes|None
    status:str
    mode:str
    raw_sha:str
    source_key_sha:str|None
    model_sha:str|None
    anchor_sha:tuple[str,...]
    property_receipt_sha:str|None
    digest:str
    @property
    def direction(self):return None if self.direction_bytes is None else np.frombuffer(self.direction_bytes,dtype='<f4')
    @property
    def raw_geometry(self):return None if self.raw_geometry_bytes is None else np.frombuffer(self.raw_geometry_bytes,dtype='<f4')
    @property
    def property_residual(self):return None if self.property_residual_bytes is None else np.frombuffer(self.property_residual_bytes,dtype='<f4')

class DirectionV7:
    """Source-only direction, opt-in. Actual angle/norm and owner admission outside.
    Query markers included literally but never select one participant to emit target.
    """
    def __init__(self,*,enabled=False,seed=0):
        require(type(enabled)is bool and type(seed)is int and 0<=seed<2**31,'explicit opt-in')
        self.enabled=enabled;self.seed=seed;self.core=CoreGeometry(seed);self.layout=TrajectoryLayout()
        self._ledger={};self._refs=set();self._contexts=set();self._gate=None;self._model_sha=None;self._property=None
        g=np.random.default_rng(np.random.SeedSequence([seed,7601]));self._perm=g.permutation(64);self._sign=np.where(g.random(64)<.5,-1.,1.)
    def _raw(self,raw):
        f=parse(raw);require(f is not None,'source grammar')
        s=Source('runtime-'+sha(raw)[:32],0,raw,'heldout','runtime',-1,'identity')
        x=self.core.encode(s)
        facet='identity'if f.property_marker is None else f.property_marker.text(raw)
        q=.35*code(self.seed,'V7.literal-query',[f.query_marker.text(raw),facet],self.layout.query)
        c=.20*code(self.seed,'V7.literal-situation',[f.situation.text(raw)],self.layout.context)
        vs=[self.core.atlas._raw_blocks(o)[1]for o in observations(s)]
        anchors=tuple(vector_sha(v['identity'])for v in vs)
        return np.concatenate((x,q,c)),anchors,vs
    def enroll(self,sources):
        require(not self._ledger and sources,'prospective single enrollment')
        rows=tuple(sources);ledger={};split_refs=defaultdict(set);families=defaultdict(set);seen=set()
        by=defaultdict(list)
        for s in rows:
            require(type(s)is Source and s.split in ('fit','cal')and parse(s.raw)is not None,'exact FIT/CAL source')
            require(s.source_id not in ledger and s.digest not in seen,'duplicate source')
            ledger[s.source_id]=s;seen.add(s.digest)
            split_refs[s.split].update(pair_group(s.raw));families[s.split].add(source_family(s.raw));by[s.split].append(s)
        require(not split_refs['fit']&split_refs['cal'] and not families['fit']&families['cal'],'independent ref/source family split')
        report={}
        for split,rs in by.items():
            buckets=defaultdict(list);qs=defaultdict(list)
            for s in rs:
                f=parse(s.raw);k=(f.situation.text(s.raw),tuple(observed_components(s.raw)[i]for i in sorted(range(2),key=lambda j:f.participants[j].identity.text(s.raw))),f.template,f.query_marker.text(s.raw),None if f.property_marker is None else f.property_marker.text(s.raw))
                buckets[k].append(s)
                qs[(relation_key(s.raw),f.template,None if f.property_marker is None else f.property_marker.text(s.raw))].append(s)
            pairs=[];qp=[]
            for b in buckets.values():
                if len(b)!=2:continue
                a,c=b
                if core_key(a.raw)==core_key(c.raw):continue
                x,aa,_=self._raw(a.raw);y,ba,_=self._raw(c.raw)
                sl=self.layout.slices();distance=float(1-np.clip(unit(x)@unit(y),-1,1))
                ok=aa==ba[::-1]and np.array_equal(x[sl['identity_common']],y[sl['identity_common']])and np.array_equal(x[sl['role_contrast']],-y[sl['role_contrast']])and distance>=.15
                pairs.append(dict(group=pair_group(a.raw),a=a.source_id,b=c.source_id,distance=distance,passed=bool(ok)))
            for b in qs.values():
                if len(b)!=2:continue
                a,c=b
                x,aa,_=self._raw(a.raw);y,ba,_=self._raw(c.raw)
                sl=self.layout.slices();qsl=sl['query']
                ok=aa==ba and np.array_equal(x[:qsl.start],y[:qsl.start])and np.array_equal(x[qsl.stop:],y[qsl.stop:])and np.linalg.norm(x[qsl]-y[qsl])>=.001
                qp.append(dict(group=pair_group(a.raw),a=a.source_id,b=c.source_id,passed=bool(ok)))
            report[split]={'swap_pairs':pairs,'query_pairs':qp,'groups':len({tuple(p['group'])for p in pairs}),
                           'qualified':len(pairs)>=2 and len(qp)>=2 and len({tuple(p['group'])for p in pairs})>=2 and len({tuple(p['group'])for p in qp})>=2 and all(p['passed']for p in pairs+qp)}
        self._gate=dict(qualified=set(report)=={'fit','cal'}and all(v['qualified']for v in report.values()),splits=report)
        self._ledger=ledger;self._refs=split_refs['fit']|split_refs['cal'];self._contexts={parse(s.raw).situation.text(s.raw)for s in rows}
        self._digest()
        return copy.deepcopy(self._gate)
    def _digest(self):
        self._model_sha=sha(canon({'enabled':self.enabled,'seed':self.seed,'gate':self._gate,'sources':[(s.source_id,s.digest,s.split,s.revision)for s in sorted(self._ledger.values(),key=lambda z:z.source_id)],
          'sketch':{k:v.receipt()for k,v in self.core.s.items()},'sham':[self._perm.tolist(),self._sign.tolist()],'property_model':None if self._property is None else self._property.summary()['model_sha']}))
    def attach_property(self,bridge):
        from property_bridge_v7 import PropertyBridgeV7
        require(type(bridge)is PropertyBridgeV7 and bridge.config.enabled and bridge._model_sha is not None and self._gate is not None,'qualified property source sidecar required')
        for sid,s in bridge._ledger.items():
            v=self._ledger.get(sid);require(v is not None and (s.raw,s.revision,s.split)==(v.raw,v.revision,v.split),'property support mismatch; no foreign law map')
        # Reconstruct from exact enrolled source evidence, not supplied coefficients.
        rebuilt=PropertyBridgeV7(bridge.config)
        for w in (0,1):rebuilt.observe_window([s for s in bridge._ledger.values()if s.window==w],w)
        rebuilt.fit();require(rebuilt.verify_snapshot(bridge.snapshot()),'property reconstruction mismatch')
        self._property=rebuilt;self._digest()
    def _residual(self,raw,vs):
        if self._property is None:return None,None
        rec=self._property.sidecar(raw,np.zeros(64,dtype=np.float32))
        ds=[]
        for p,v in zip(rec.participants,vs):
            da=np.zeros(10);db=np.zeros(10)
            r=p['directions']['B_to_A']['bounded_residual']
            if r is not None:da=.55*r[0]*code(self.seed,'A-value',['mass','1','number',0.,20.],10)
            r=p['directions']['A_to_B']['bounded_residual']
            if r is not None:
                for z,label in zip(r,self._property._vocab):db+=z*code(self.seed,'B-observed',list(label),10)/math.sqrt(2)
            x=np.concatenate((da,db));bound=.25*float(np.linalg.norm(np.concatenate((v['a'],v['b']))))
            ds.append(x*min(1.,bound/max(np.linalg.norm(x),1e-12)))
        if len(ds)!=2 or not any(np.linalg.norm(d)>1e-12 for d in ds):return None,rec.digest
        a,b=ds;out=np.zeros(64,dtype=np.float64);sl=self.layout.slices()
        out[sl['fact_common']]=self.core.s['fact_common'].apply((a+b)/math.sqrt(2))
        out[sl['fact_role']]=self.core.s['fact_role'].apply((a-b)/math.sqrt(2))
        # Bound after sketch as well: no amplification of canonical fact coordinates.
        fa,fb=[np.concatenate((v['a'],v['b']))for v in vs]
        rawfact=np.concatenate((self.core.s['fact_common'].apply((fa+fb)/math.sqrt(2)),self.core.s['fact_role'].apply((fa-fb)/math.sqrt(2))))
        out*=min(1.,.25*float(np.linalg.norm(rawfact))/max(float(np.linalg.norm(out)),1e-12))
        # Never mixed into direction automatically.
        return np.asarray(out,dtype='<f4').tobytes(),rec.digest
    def direction(self,raw,mode='canonical'):
        require(type(raw)is bytes and mode in ('canonical','global_sham'),'exact source and control arm')
        d=None;g=None;r=None;anchors=();pr=None;f=parse(raw);k=gate_key(raw);status='disabled'
        if self.enabled:
            if self._gate is None or not self._gate['qualified']:status='unqualified_source_geometry'
            elif f is None:status='invalid_grammar'
            elif not set(pair_group(raw))<=self._refs:status='unknown_ref_geometry_only'
            elif f.situation.text(raw)not in self._contexts:status='unknown_context'
            else:
                x,anchors,vs=self._raw(raw);g=np.asarray(x,dtype='<f4').tobytes()
                u=np.asarray(unit(x),dtype='<f4')
                if mode=='global_sham':u=np.asarray(u[self._perm]*self._sign,dtype='<f4')
                d=u.tobytes();r,pr=self._residual(raw,vs);status='qualified_source_direction_sidecar'
        fields=dict(status=status,mode=mode,raw_sha=sha(raw),source_key_sha=None if k is None else sha(canon(k)),model_sha=self._model_sha,anchor_sha=anchors,property_receipt_sha=pr)
        return DirectionReceipt(d,g,r,**fields,digest=sha(canon(dict(fields,direction_sha=None if d is None else sha(d),raw_geometry_sha=None if g is None else sha(g),property_residual_sha=None if r is None else sha(r)))))
