"""V15 reserved composition contract; actual native activation is hard-closed.
Source geometry never receives teacher IDs. Fixtures can exercise real native
ReadoutMath/BankView and frozen G12 admission, not a native owner policy.
"""
from __future__ import annotations
import contextlib,hashlib,json,math,os,threading
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
import numpy as np
import torch
from typed_geometry import require,sha,canon
from g12_source_panel import parse,key,PATTERNS,deranged_routes
from source_panel import Source
from relation_gate import BankView,digest,TELEMETRY
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.cognition.language.parts.banks import ReadoutBanks
from relation_gate import FIELDS,NATIVE_IMPRINT

from g12_precleanup_admission import MERGE
from unified_kernel_v14 import current_task

ARMS=('stock','keyed','preserve','cue','composed','composed_cue_sham','composed_deranged')
ANGLE=.25

def verify_pins():
    p=Path(__file__).with_name('V15_SOURCE_PINS.json');root=Path(__file__).resolve().parents[3]
    h=json.loads(p.read_text())
    require(all(sha((root/n).read_bytes())==v for n,v in h.items()),'exact frozen V15 native/helper/source receipt pins')
    return len(h)

def tsha(x):return sha(x.detach().cpu().contiguous().numpy().tobytes())
def tensor64(q):
    require(type(q)is torch.Tensor and q.device.type=='cpu' and q.dtype==torch.float32 and q.shape==(64,) and bool(torch.isfinite(q).all()),'actual finite CPU FP32 64D')
    return q
@dataclass(frozen=True)
class Policy:
    arm:str='stock'
    def __post_init__(self):require(self.arm in ARMS,'declared V15 fixture arm')
    @property
    def keyed(self):return self.arm in ('keyed','cue','composed','composed_cue_sham','composed_deranged')
    @property
    def preserve(self):return self.arm in ('preserve','composed','composed_cue_sham','composed_deranged')
    @property
    def cue(self):return self.arm in ('cue','composed','composed_cue_sham','composed_deranged')
    @property
    def sham(self):return self.arm=='composed_deranged'
    @property
    def native_status(self):return 'closed_until_independent_native_qualification'
@dataclass(frozen=True)
class Packet:
    source_id:str;revision:int;raw:bytes;token_ids:tuple;pieces:tuple
    @property
    def digest(self):return sha(canon(dict(source=self.source_id,revision=self.revision,grammar='G12',raw=sha(self.raw),ids=self.token_ids,pieces=tuple(sha(p)for p in self.pieces))))

def actual_bpe(core,s):
    from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
    ids=tuple(core.encode_text(s.prompt));pieces=tuple(bytes(_GPT2_BYTE_DECODER[c]for c in core._id_to_token_raw[t])for t in ids)
    require(0<len(ids)<=512 and all(type(t)is int and 0<=t<50256 for t in ids)and b''.join(pieces)==b' '+s.raw,'exact actual raw BPE pieces')
    return Packet(s.source_id,s.revision,s.raw,ids,pieces)

@dataclass(frozen=True)
class Witness:
    source:Source; bpe:Packet; route:tuple; spans:tuple; sites:tuple
    @property
    def digest(self):return sha(canon(dict(raw=self.source.digest,bpe=self.bpe.digest,route=self.route,spans=self.spans,sites=self.sites)))

def witness(core,s):
    require(type(s)is Source,'exact frozen source type')
    p=parse(s.raw);require(p is not None,'finite literal source grammar')
    b=actual_bpe(core,s);r=key(s);m=PATTERNS[p.template].fullmatch(s.raw)
    names=('sref','rref','role','facet');sp=tuple((n,*m.span(n))for n in names)
    spans=[];at=0
    for piece in b.pieces:
        spans.append((at,at+len(piece)));at+=len(piece)
    require(at==len(s.raw)+1,'actual full BPE bytes')
    sites=tuple(tuple(i for i,(l,h)in enumerate(spans)if l<end+1 and h>start+1)for _,start,end in sp)
    require(all(sites),'all ref/role/facet literal pieces witnessed')
    return Witness(s,b,r,sp,sites)

def source_sites(w,stock):
    """Membership is not enough: exact occurrence order, including repeats."""
    ids=w.bpe.token_ids;wanted=set(stock);ix=tuple(j for j,t in enumerate(ids)if t in wanted)
    require(tuple(ids[j]for j in ix)==tuple(stock),'actual stock occurrence sequence unambiguous')
    return ix

def retained(w,stock,preserve):
    ix=source_sites(w,stock);sites=set(ix)
    if preserve:sites.update(i for group in w.sites for i in group)
    sites=tuple(sorted(sites));ids=tuple(w.bpe.token_ids[i]for i in sites)
    return dict(stock=tuple(stock),stock_sites=ix,ids=ids,sites=sites,protected=tuple(sorted({i for g in w.sites for i in g})),
                complete=all(i in sites for g in w.sites for i in g))

def anchor(k):
    """Domain-separated G11-style fixed literal direction; not learned meaning."""
    bits=np.unpackbits(np.frombuffer(hashlib.sha256(canon(('V15.G12.literal-role-facet',k))).digest(),dtype=np.uint8))[:64].astype(np.float64)
    return (2*bits-1)/8

def transport(q,k):
    q=tensor64(q);a=q.detach().numpy().astype(np.float64);n=float(np.linalg.norm(a));require(n>1e-8,'nonzero actual source query')
    u=a/n;d=anchor(k);t=d-float(d@u)*u;tn=float(np.linalg.norm(t));require(tn>1e-8,'nondegenerate fixed source tangent')
    z=(n*(math.cos(ANGLE)*u+math.sin(ANGLE)*t/tn)).astype(np.float32);zz=z.astype(np.float64);nn=float(np.linalg.norm(zz));angle=math.acos(float(np.clip((zz@u)/nn,-1,1)))
    require(abs(nn/n-1)<2e-6 and abs(angle-ANGLE)<2e-6,'matched actual norm/geodesic angle')
    return torch.from_numpy(z),dict(angle=angle,before_norm=n,after_norm=nn,direction_sha=sha(d.tobytes()))

class Registry:
    """Immutable registered source identities; held raw fields never fit a map."""
    def __init__(self,sources,seed=3571):
        rows=tuple(sources);d={s.source_id:s for s in rows};require(len(d)==len(rows)and len({s.raw for s in rows})==len(rows),'unique raw/source registry')
        train=[s for s in rows if s.split=='train'];require(all(type(s)is Source and parse(s.raw)is not None for s in rows),'exact G12 inventory')
        self._rows=MappingProxyType(d);self._train=frozenset(s.source_id for s in train)
        self._keys=frozenset(key(s)for s in train);self._refs=frozenset(r for s in train for r in key(s)[0]);self._sham=MappingProxyType(deranged_routes(rows,seed))
    def known(self,s):return self._rows.get(s.source_id)is s and s.revision==0 and set(key(s)[0])<=self._refs
    def route(self,s,sham=False):
        if not self.known(s):return None
        k=key(s)
        # New valid ordered relation can be learned only from an enrolled train source;
        # a held new relation has no learned route and must not borrow a foreign.
        if k not in self._keys:return None
        return self._sham.get(s.source_id)if sham else k
    def enrolled_train(self,s):return self._rows.get(s.source_id)is s and s.source_id in self._train

class Contract:
    """One fixture owner, one source transaction, fixed order, no runtime hooks.
    Caller must provide actual native stock filter list and actual delivered
    stimulus/SDR occurrence lists before query transport; no target or raw logits.
    """
    def __init__(self,reg,policy=Policy(),*,fixture=False):
        require(type(reg)is Registry and type(policy)is Policy,'exact V15 policy');verify_pins();self._registry=reg;self._policy=policy;self._fixture=fixture;self._lease=None;self._owner=None
    @property
    def policy(self):return self._policy
    @contextlib.contextmanager
    def scope(self,core,source,rows,*,training=False):
        require(self._fixture,'V15 native activation hard-closed')
        require(self._lease is None and (self._owner is None or self._owner is core),'one fixture owner/source lease')
        self._owner=core;lease=(os.getpid(),threading.get_ident(),current_task(),object());self._lease=lease
        try:
            tx=Transaction(self,lease,core,source,rows,training);yield tx
        finally:self._lease=None

class Transaction:
    def __init__(self,c,lease,core,s,rows,training):
        self.c=c;self.lease=lease;self.core=core;self.s=s;self.ro=core.dendritic_plateau_readout
        self.rows=tuple(frozenset(k)for k in rows);require(len(self.rows)==len(self.ro.w_ca3_attractors),'actual row-sidecar cardinality')
        self.training=bool(training);self.stage='open';self.log=[];self.w=None;self.plan=None;self.query=None;self.output=None;self.selected=None;self.route=None
        self.bank_pre=digest(self.ro);self.source_admitted=False
        reg=c._registry
        if type(s)is Source and parse(s.raw)is not None and reg.known(s):
            self.w=witness(core,s);self.route=reg.route(s,c.policy.sham)
        if c.policy.arm=='stock':self.status='stock'
        elif self.w is None:self.status='unknown_or_revision_refused_stock'
        elif self.route is None:self.status='unlearned_route_refused_stock'
        elif self.training and not reg.enrolled_train(s):self.status='read_only_refused_stock'
        else:self.status='fixture_candidate';self.source_admitted=True
        self.log.append(dict(stage='source',status=self.status,source=s.source_id,raw_sha=s.digest,route=None if self.route is None else repr(self.route),witness=None if self.w is None else self.w.digest,native_active=False,output_authority=False))
    def own(self,stage):
        require(self.c._lease is self.lease and self.lease[:3]==(os.getpid(),threading.get_ident(),current_task())and self.c._owner is self.core and self.core.dendritic_plateau_readout is self.ro,'live owner/source lease')
        require(self.stage==stage,'one exact phase, no duplicate transformations')
        require(digest(self.ro)==self.bank_pre,'unchanged native bank before writer')
    def plan_filter(self,stock):
        self.own('open');self.stage='planned'
        if not self.source_admitted:
            self.plan=dict(stock=tuple(stock),ids=tuple(stock),sites=(),protected=(),complete=False)
        else:self.plan=retained(self.w,tuple(stock),self.c.policy.preserve)
        self.log.append(dict(stage='filter',**self.plan));return self.plan['ids']
    def delivered(self,stimulus_ids,sdr_ids,q,sdr=None):
        self.own('planned');require(tuple(stimulus_ids)==tuple(sdr_ids)==self.plan['ids'],'actual delivered occurrence lists before physical query')
        self.stage='delivered';self.query=tensor64(q);self.query_sha=tsha(q)
        if sdr is not None:
            require(type(sdr)is torch.Tensor and sdr.dtype==torch.float32 and sdr.device.type=='cpu'and sdr.shape==(2048,)and bool(torch.isfinite(sdr).all()),'actual native SDR shape')
            self.sdr=sdr;self.sdr_sha=tsha(sdr)
        else:self.sdr=None;self.sdr_sha=None
        self.log.append(dict(stage='physical_retained_fixture',ids=tuple(stimulus_ids),actual_q_sha=self.query_sha,sdr_sha=self.sdr_sha,occurrence_complete=self.plan['complete'],native_physical_receipt=False))
        return q
    def cleanup(self):
        self.own('delivered');q=self.query;require(tsha(q)==self.query_sha and (self.sdr is None or tsha(self.sdr)==self.sdr_sha),'unchanged actual input query and SDR')
        p=self.c.policy;cue=q;meta={'angle':0.}
        eligible=list(range(len(self.rows)))
        if self.source_admitted and p.keyed:eligible=[j for j,ks in enumerate(self.rows)if self.route in ks]
        if self.source_admitted and p.cue:
            # Missing literal sites means no source cue authority; no partial alteration.
            if not self.plan['complete']:
                self.status='cue_refused_missing_physical_occurrences';self.log.append(dict(stage='cue_refused',reason=self.status));self.source_admitted=False;eligible=list(range(len(self.rows)))
            else:
                direction_route=self.c._registry.route(self.s,True)if p.arm=='composed_cue_sham'else self.route
                require(direction_route is not None,'source-deranged reference cue available')
                cue,meta=transport(q,direction_route);meta['direction_route']=repr(direction_route)
        self.log.append(dict(stage='precleanup_cue',source_raw_sha=self.s.digest,base_sha=tsha(q),actual_sha=tsha(cue),**meta))
        # Native read method on actual full/eligible view, no external row. Empty
        # supported route uses the real no-bank path, never foreign fallback.
        if not self.source_admitted or not p.keyed:
            sub=self.ro;pole,info=ReadoutMath.clean_up_stimulus_in_ca3_attractor(sub,cue,q_sdr2048=self.sdr)
            row=None if sub.last_top_pole_idx<0 else int(sub.last_top_pole_idx)
        else:
            sub=BankView(self.ro,eligible);pole,info=ReadoutMath.clean_up_stimulus_in_ca3_attractor(sub,cue,q_sdr2048=self.sdr)
            local=int(sub.last_top_pole_idx);row=None if local<0 else eligible[local]
            for f in TELEMETRY:setattr(self.ro,f,(-1 if row is None else row)if f=='last_top_pole_idx'else getattr(sub,f))
        self.selected=row;self.output=pole;self.cue=cue;self.stage='cleaned'
        n=len(self.rows);nn=torch.nn.functional.normalize(cue,dim=0);scores=self.ro.w_ca3_attractors@nn if n else torch.empty(0)
        glob=float(scores.max())if n else None;em=max((float(scores[j])for j in eligible),default=None)
        self.log.append(dict(stage='cleanup',eligible=eligible,actual_row=row,foreign_fallback=False if self.source_admitted and p.keyed else None,
            actual_positive=bool(info and row is not None and float(info[0][0])>=.25),eligible_max=em,global_max=glob,merge_threshold=MERGE,actual_pole_sha=tsha(pole)))
        # G12 only under actual eligible positive same-source cleanup, train and
        # distinct globally. No foreign positive for first admission. Preserve-only
        # can retain occurrences but doesn't authorize rewriting a foreign row.
        if self.source_admitted and self.training and p.preserve and row is not None and self.route in self.rows[row] and info and float(info[0][0])>=.25:
            require(torch.equal(pole,self.ro.w_ca3_attractors[row])and torch.equal(info[0][1],pole),'live exact retrieved row')
            if em is not None and em<MERGE and glob is not None and glob<MERGE:
                self.output=nn;self.selected=None
                self.log.append(dict(stage='g12_same_route_distinct_new_input',actual_sha=tsha(nn),raw_cleanup_row=row,positive=True,admitted_row=None,resonance=0.))
            else:self.log.append(dict(stage='g12_refused',reason='eligible_or_global_native_merge'))
        elif self.source_admitted and p.preserve:self.log.append(dict(stage='g12_refused',reason='no_same_route_positive_native_cleanup_or_read_only'))
        if self.source_admitted and p.keyed and not eligible:
            require(row is None and not info and sub.last_ca3_no_match,'native empty eligible-bank refusal')
            # Native no-memory q retained for the subsequent ordinary stock preparation.
            self.output=nn;self.selected=None
        return self.output,self.selected
    def prepared(self,q,selected):
        self.own('cleaned');require(tsha(tensor64(q))==tsha(self.output)and selected==self.selected,'actual retained/prepared cue and selected row join')
        self.stage='prepared';self.log.append(dict(stage='prepared',actual_q_sha=tsha(q),row=selected,output_authority=False));return q
    def fixture_native_writer(self,source,query,stimulus_ids,response_content_ids,f_mod):
        """Explicit isolated fixture call of pinned actual native writer.
        Supervised response IDs pass directly through to native arithmetic; no
        inspection/routing/geometry use. Actual returned row only, never supplied
        by a caller. No shared/class hook or native production activation.
        """
        self.own('prepared')
        require(self.training and self.source_admitted and self.c._registry.enrolled_train(self.s)and source is self.s,'same enrolled training source')
        require(tsha(tensor64(query))==tsha(self.output)and tuple(stimulus_ids)==self.plan['ids'],'exact prepared query and actual stimulus occurrence writer join')
        require(ReadoutBanks._imprint_ca3_pole is NATIVE_IMPRINT,'pinned native writer not replaced')
        n=len(self.rows);before=self.bank_pre;p=self.c.policy
        eligible=[i for i,rs in enumerate(self.rows)if self.route in rs]if p.keyed else list(range(n))
        sims=self.ro.w_ca3_attractors[eligible]@query if eligible else torch.empty(0)
        merge=bool(len(sims)and float(sims.max())>=MERGE)
        require(merge or n<128,'bounded fixture row capacity')
        # Same native subset arithmetic as frozen G12 Gate, independent fixture;
        # exact native returned row from real writer used to transplant only this row.
        sub=BankView(self.ro,eligible);candidate=BankView(self.ro,list(range(n)))
        local=NATIVE_IMPRINT(sub,query,stimulus_ids,response_content_ids,f_mod)
        if local<len(eligible):
            require(merge,'native subset merge discrepancy');row=eligible[local]
            for f in FIELDS[:3]:getattr(candidate,f)[row].copy_(getattr(sub,f)[local])
        else:
            require(not merge and local==len(eligible),'native subset append discrepancy');row=n
            for f in FIELDS[:3]:setattr(candidate,f,torch.cat([getattr(candidate,f),getattr(sub,f)[local:local+1]],dim=0))
        candidate.sdr_column_usage=sub.sdr_column_usage.clone()
        require(all(torch.equal(getattr(candidate,f)[j],getattr(self.ro,f)[j])for j in range(n)if j!=row for f in FIELDS[:3])and digest(self.ro)==before,'exact unrelated rows and prewrite owner bank')
        old={f:getattr(self.ro,f)for f in FIELDS};post=[set(rs)for rs in self.rows]
        if row==n:post.append({self.route})
        else:post[row].add(self.route)
        try:
            for f in FIELDS:setattr(self.ro,f,getattr(candidate,f))
            after=digest(self.ro);require(after==digest(candidate) and len(post)==len(self.ro.w_ca3_attractors),'actual native atomic stage bank receipt')
        except BaseException:
            for f,v in old.items():setattr(self.ro,f,v)
            raise
        if p.keyed:require(row==n or self.route in self.rows[row],'no foreign keyed writer')
        self.stage='written';self.log.append(dict(stage='writer_receipt_fixture',source=source.source_id,q_sha=tsha(query),row=row,eligible=eligible,appended=row==n,bank_before=before,bank_after=after,sidecar=tuple(tuple(sorted(repr(k)for k in rs))for rs in post),native_physical_receipt=False,output_authority=False))
        return self.log[-1]
