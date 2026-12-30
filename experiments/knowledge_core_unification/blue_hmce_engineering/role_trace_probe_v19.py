"""Owner-scoped read-only first-apical-cue causal geometry diagnostic.
The stored current source row, ctx, trace and native writer are NEVER replaced.
No source/role answer label enters this module.
"""
from __future__ import annotations
import base64,contextlib,functools,hashlib,inspect,json,math,os,threading
from dataclasses import dataclass
import numpy as np
import torch

ANGLE=.35
MODES=('own','opposite_role_same_ref','nonrole_same_role_other_ref','orthogonal_sham')
ROLE=('sender','recipient')
def need(x,m):
    if not x:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def raw(x):
    need(type(x)is torch.Tensor and x.device.type=='cpu' and x.dtype==torch.float32 and bool(torch.isfinite(x).all()),'actual native finite CPU FP32')
    return x.detach().contiguous().numpy().tobytes()
def vec(x):return dict(dtype='float32',shape=list(x.shape),sha256=sha(raw(x)),b64=base64.b64encode(raw(x)).decode())
def digest(o):return sha(json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
@contextlib.contextmanager
def hook(obj,name,f):
    old=vars(obj).get(name);had=name in vars(obj);setattr(obj,name,f)
    try:yield
    finally:
        need(vars(obj).get(name)is f,'foreign replaced role diagnostic hook')
        if had:setattr(obj,name,old)
        else:delattr(obj,name)

def unit(q):
    need(q.shape==(64,),'native source cue 64D');a=np.frombuffer(raw(q),dtype='<f4').astype(np.float64);n=np.linalg.norm(a);need(n>1e-8,'nonzero actual source cue');return a/n,float(n)
def tangent(u,d):
    t=d-u*float(u@d);n=np.linalg.norm(t);need(n>1e-8,'nondegenerate actual source contrast tangent');return t/n
def contrast(q,opposite,nonrole,mode):
    need(mode in MODES,'fixed source-only role contrast modes')
    u,n=unit(q);a,_=unit(opposite);b,_=unit(nonrole)
    ta=tangent(u,a);tb=tangent(u,b)
    # Exact orthogonal null, source-target independent deterministic bytes.
    v=np.unpackbits(np.frombuffer(hashlib.sha256(b'V19 fixed role geometry null').digest(),dtype=np.uint8))[:64].astype(np.float64)*2-1
    # Stable orthogonal complement of actual u, both source-derived directions.
    M=np.stack((u,ta,tb),axis=1);U,s,_=np.linalg.svd(M,full_matrices=False);rank=int((s>1e-10).sum());v-=U[:,:rank]@(U[:,:rank].T@v);need(np.linalg.norm(v)>1e-8,'orthogonal sham not degenerate');v/=np.linalg.norm(v)
    need(max(abs(float(v@w))for w in (u,ta,tb))<1e-8,'actual sham orthogonal to both source tangents')
    if mode=='own':return q,dict(angle=0.,norm_before=n,norm_after=n,orthogonality=0.,source_direction_sha=None)
    d={'opposite_role_same_ref':ta,'nonrole_same_role_other_ref':tb,'orthogonal_sham':v}[mode]
    y=torch.from_numpy((n*(math.cos(ANGLE)*u+math.sin(ANGLE)*d)).astype(np.float32));z,m=unit(y);angle=math.acos(float(np.clip(z@u,-1,1)))
    need(abs(angle-ANGLE)<2e-6 and abs(m/n-1)<2e-6,'matched actual source-cue angle/norm')
    return y,dict(angle=angle,norm_before=n,norm_after=m,orthogonality=float(u@d),source_direction_sha=sha(d.tobytes()))

@dataclass(frozen=True)
class BoundRow:
    key:tuple
    row:int
    source_id:str
    raw_sha:str
    pole_sha:str
    writer_sha:str
    trace_receipt_sha:str
    partner_ref:str

class RoleBank:
    """Owner-bound exact eight original TRAIN role/ref keys and actual row history.
    No teacher payload/trace token read. Native row trace status only.
    """
    def __init__(self,core,gate,sources,parse,writer_records,trace_records,*,fixture=False):
        self.core=core;self.gate=gate;self.ro=core.dendritic_plateau_readout;self.parse=parse;self.pid=os.getpid();self.thread=threading.get_ident();self.side=gate.row_digest();self.refs={};self.rows={};self.sources={s.source_id:s for s in sources}
        need(gate.core is core and gate.ro is self.ro and gate.mode=='keyed' and len(gate.rows)==len(self.ro.w_ca3_attractors)==8,'exact acquired current role bank with eight rows')
        train=[s for s in sources if s.split=='train'];need(len(train)==8 and len(self.sources)==len(sources),'exact fixed eight TRAIN source instances')
        for s in train:
            f=parse(s.raw);k=f.key;need(len(k)==3 and k[0]=='observed_badge_role'and k[1]in ROLE and gate.key_fn(s)==k and k not in self.rows,'actual literal TRAIN role/ref source')
            ix=[i for i,rs in enumerate(gate.rows)if k in rs];need(len(ix)==1 and gate.rows[ix[0]]=={k},'one genuine live row per enrolled source key');i=ix[0]
            ws=[w for w in writer_records if w.get('stage')=='relation_write' and w.get('source')==s.source_id and w.get('raw_sha')==s.digest and w.get('source_key')==repr(k) and w.get('route_key')==repr(k) and w.get('row')==i and not w.get('cross_route_merge')]
            ts=[w for w in trace_records if w.get('stage')=='relation_trace' and w.get('source')==s.source_id and w.get('row')==i and w.get('status')=='unique']
            need(ws and ts and self.ro.episode_trace_status(i)=='unique','actual original TRAIN source writer and native unique trace receipt')
            partner=next(r[1]for r in f.participants if r[0]!=k[1]);q=self.ro.w_ca3_attractors[i]
            self.rows[k]=BoundRow(k,i,s.source_id,s.digest,sha(raw(q)),digest(ws[-1]),digest(ts[-1]),partner)
        need(len(self.rows)==8 and len({k[2]for k in self.rows})==4 and all(('observed_badge_role',ROLE[1-ROLE.index(k[1])],k[2])in self.rows and ('observed_badge_role',k[1],v.partner_ref)in self.rows for k,v in self.rows.items()),'crossed role/ref and matched nonrole train controls')
        self.pole_hashes=tuple(sha(raw(v))for v in self.ro.w_ca3_attractors)
        self.trace_hashes=tuple(sha(getattr(self.ro,n).detach().cpu().contiguous().numpy().tobytes())for n in ('w_episode_trace','w_episode_trace_len'))
        self.bank_sha=digest(dict(side=self.side,rows=[vars(v)for _,v in sorted(self.rows.items())],poles=self.pole_hashes,opaque_trace_hashes=self.trace_hashes))
        self.fixture=fixture
    def verify(self):
        need(os.getpid()==self.pid and threading.get_ident()==self.thread and self.core.dendritic_plateau_readout is self.ro and self.gate.row_digest()==self.side and tuple(sha(raw(v))for v in self.ro.w_ca3_attractors)==self.pole_hashes and tuple(sha(getattr(self.ro,n).detach().cpu().contiguous().numpy().tobytes())for n in ('w_episode_trace','w_episode_trace_len'))==self.trace_hashes,'same owner/thread/actual immutable bank and row authority')
    def key(self,s):
        self.verify();need(self.sources.get(s.source_id)is s and s.split in ('train','heldout'),'exact observed known raw source object')
        f=self.parse(s.raw);need(f is not None and f.key in self.rows and self.gate.key_fn(s)==f.key,'known literal role/ref witness')
        return f.key
    def refs_for(self,s):
        k=self.key(s); own=self.rows[k];opp=self.rows[('observed_badge_role',ROLE[1-ROLE.index(k[1])],k[2])];non=self.rows[('observed_badge_role',k[1],own.partner_ref)];need(len({own.row,opp.row,non.row})==3,'distinct actual source geometry only')
        return own,opp,non

class RoleProbe:
    """Install AFTER pinned G11 source_scope and BEFORE actual cap observer.
    Only the natively returned first cue is perturbed. Own context remains
    unchanged; native apical code and transmission receive actual cue naturally.
    """
    def __init__(self,bank,s,mode,geo,emit):
        need(type(bank)is RoleBank and mode in MODES,'bounded experimental read-only role geometry')
        self.b=bank;self.s=s;self.mode=mode;self.geo=geo;self.emit=emit;self.own,self.opp,self.non=bank.refs_for(s);self.calls=[];self.token=None;self.active=False
    def _live(self):
        self.b.verify();self.b.gate.check();need(self.b.gate.batch is None,'read-only scoped source gate, no teacher/writer')
        p=[r for r in self.geo if r.get('stage')=='prepared_native_cue' and r.get('source')==self.s.source_id]
        need(len(p)==1 and p[0]['selected_row']==self.own.row,'actual current prepared source row witness')
        a=[r for r in self.geo if r.get('stage')=='actual_apical_context']
        need(a and a[-1]['row']==self.own.row and a[-1]['status']=='unique' and a[-1]['reason']=='native_selected_source_row','actual native own row context')
    @contextlib.contextmanager
    def scope(self):
        need(not self.active and self.token is None,'one current owner role diagnostic scope')
        self.active=True;c=self.b.core;ro=self.b.ro
        oldcue=c._language_apical_cue;oldtoken=c._language_token_components;oldcode=ro.apical_episode_code;oldtrans=c._transmit_temporal_vector
        @functools.wraps(oldcue)
        def cue(ctx,pos):
            out=oldcue(ctx,pos)
            if pos!=0:return out # exact natural stock continuation; never read teacher-associated trace item
            need(self.active and self.token is not None and self.token['position']==0 and not self.token['cue_seen'],'one actual first cue within native token call')
            self._live();need(ctx.get('pole_idx')==self.own.row and ctx.get('trace_status')=='unique' and out is not None and sha(raw(out))==self.own.pole_sha,'native first cue equals own real CA3 source pole')
            self.token['cue_seen']=True
            y,z=contrast(out,ro.w_ca3_attractors[self.opp.row],ro.w_ca3_attractors[self.non.row],self.mode);self.token['cue']=dict(own=vars(self.own),opposite=vars(self.opp),nonrole=vars(self.non),original=vec(out),actual_return=vec(y),**z,context_row=self.own.row,trace_replaced=False)
            return y
        @functools.wraps(oldcode)
        def code(x):
            if self.token is not None and self.token['position']==0 and self.token.get('cue_seen'):
                need(sha(raw(x))==self.token['cue']['actual_return']['sha256'] and self.token.get('code') is None,'actual native SWR apical code consumed returned cue byte-exact')
                y=oldcode(x);self.token['code']=dict(input=vec(x),output=vec(y));return y
            return oldcode(x)
        @functools.wraps(oldtrans)
        def transmit(x):
            y=oldtrans(x)
            if self.token is not None and self.token['position']==0 and self.token.get('cue_seen'):
                need(self.token.get('transmit') is None,'one first native temporal mesh-state transmit after current cue')
                self.token['transmit']=dict(input=vec(x),output=vec(y))
            return y
        @functools.wraps(oldtoken)
        def token(q,prefix,pos,*a,**kw):
            need(self.token is None,'no nested or foreign source token call')
            self.token=dict(position=pos,prefix=list(prefix),q=vec(q),cue_seen=False,mode=self.mode,source_id=self.s.source_id,source_sha=self.s.digest,bank_sha=self.b.bank_sha,before_tick=int(c.chemistry.tick))
            try:
                y=oldtoken(q,prefix,pos,*a,**kw)
                if pos==0:
                    t=self.token;need(t['cue_seen'] and t.get('transmit') is not None,'actual first own-source cue and native mesh transmit observed')
                    ctx=c._last_mesh_context;need(ctx['ca3_pole_idx']==self.own.row and ctx['ca3_trace_status']=='unique' and ctx['ca3_cue_available'],'actual physical context kept current own row')
                    # If stock uses trace fallback without calling apical code,
                    # do NOT call it to manufacture one. Native mesh context is
                    # still observed; distinguish explicit code consumer.
                    out=y[1];t.update(end_tick=int(c.chemistry.tick),presented=vec(out.presented_input),read=vec(c.spiking_language_loop.decoder_input(c.spiking_language_loop.last_features)),native_frames=[int(f.tick_id)for f in out.zone_event_frames],actual_swr_status=ctx['ca3_swr_status'],actual_code_consumed=t.get('code')is not None,output_authority=False,foreign_row_authority=False,teacher_injected=False)
                    t['receipt_sha']=digest(t);self.calls.append(t);self.emit(dict(stage='v19_actual_onset_geometry',**t))
                return y
            finally:self.token=None
        try:
            with contextlib.ExitStack()as stack:
                for obj,n,f in ((c,'_language_apical_cue',cue),(ro,'apical_episode_code',code),(c,'_transmit_temporal_vector',transmit),(c,'_language_token_components',token)):stack.enter_context(hook(obj,n,f))
                yield self
            need(self.token is None and self.calls,'actual onset geometry receipt required');self.b.verify()
        finally:self.active=False

def join_physical(probe,cap_events,ranks,*,native_feature_hash):
    """Independently join observed actual temporal output to native cap input,
    committed full-vocab read and score; no claim that geometry changes policy.
    """
    t=probe.calls[0];need(len(probe.calls)==1,'single current first cue diagnostic window')
    phys=[e for e in cap_events if e.get('stage')=='physical' and not e['prep'] and e['position']==0 and e['tick'] in t['native_frames']]
    need(phys and t['presented']['sha256']==t['transmit']['output']['sha256'] and all(p['input']['sha256']==t['transmit']['output']['sha256']for p in phys),'actual transmitted first-cue mesh state reached native physical tick input')
    comp=[e for e in cap_events if e.get('stage')=='decoder_component' and e['pos']==0 and e['read']['sha256']==t['read']['sha256']]
    need(comp and ranks and ranks[0]['position']==0,'actual native SLL read from selected first cue')
    r=ranks[0];score_digest=None;winner=None
    a=np.frombuffer(base64.b64decode(t['read']['b64'],validate=True),dtype='<f4').copy()
    need(sha(a.tobytes())==t['read']['sha256'] and (not r['eventful'] or native_feature_hash(a)==r['feature_sha256']),'exact committed native full-vocab read provenance')
    if r['eventful']:
        b=base64.b64decode(r['score_f32_b64'],validate=True);a=np.frombuffer(b,dtype='<f4');need(a.size==50257 and np.isfinite(a).all()and sha(b)==r['score_f32_sha256'] and int(a.argmax())==r['winner'],'actual independent full-vocab winner');score_digest=sha(b);winner=int(a.argmax())
    return dict(physical_ticks=[p['tick']for p in phys],physical_pin_exact=True,code_consumed=t['actual_code_consumed'],actual_read_sha=t['read']['sha256'],full_score_sha=score_digest,winner=winner,eventful=r['eventful'],cue_receipt=t['receipt_sha'],output_authority=False)
