"""Pinned read-only source mixture/temporal codec observer.
No new physical tick, no source/target authority, no live/default activation.
Use only one disposable exact Flat owner in an existing evaluation context.
The source key and outer owner anchor are caller declarations, independently
joined to actual scoped source/owner receipts by the experiment auditor.
"""
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import asyncio
import base64
import functools
import hashlib
import math
import os
from pathlib import Path
import sys
import threading
import torch
from torch.nn import functional as F
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.cortex.genesis_engine import ThetaGammaSpikingPhaseMultiplexer as Codec
from ziwago.organism.trainer_handoff import data_sha256, runtime_source_sha256

RUNTIME="87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71"
FLAT_SHA="65a3d70f2b944a4e4b4f0421fe7eeb1f2cc2354c4b087f61d2ec62b12165dd30"
CODEC_SHA="9ff09f502e555c5cd8117fccaa45fda9d3a9b8becf254ef27e26d339766b478d"
_COMPONENT=Flat._language_token_components
_TRANSMIT=Flat._transmit_temporal_vector
_ENCODE=Codec.encode_roles_into_theta_spike_train
_DECODE=Codec.decode_roles_from_theta_spike_train
_MAX_CELLS=65536
_VEC_KEYS=("q_vec","syntax_context","syntax_drive","syntax_query",
           "readout_context","episodic_context","tdr_context","apical_context",
           "mesh_base_state","mesh_state")

def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def valid_pin(x):return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)
def text_id(x):return type(x)is str and 0<len(x)<=256 and "\x00"not in x
def actor():
    try: task=asyncio.current_task()
    except RuntimeError: task=None
    return os.getpid(),threading.current_thread(),task
def verify_source(full=True):
    for method,pin in ((_COMPONENT,FLAT_SHA),(_TRANSMIT,FLAT_SHA),(_ENCODE,CODEC_SHA),(_DECODE,CODEC_SHA)):
        need(sha(Path(method.__code__.co_filename).read_bytes())==pin,"exact native source pin")
    need(Flat._language_token_components is _COMPONENT and Flat._transmit_temporal_vector is _TRANSMIT and Codec.encode_roles_into_theta_spike_train is _ENCODE and Codec.decode_roles_from_theta_spike_train is _DECODE,"unmodified exact native source identities")
    if full:need(runtime_source_sha256()==RUNTIME,"exact native runtime pin")
def pack(t,shape=None):
    need(type(t)is torch.Tensor and t.device.type=="cpu" and t.dtype==torch.float32 and 0<t.numel()<=_MAX_CELLS and bool(torch.isfinite(t).all()),"bounded actual FP32 CPU tensor")
    if shape is not None:need(tuple(t.shape)==tuple(shape),"exact packet shape")
    b=t.detach().contiguous().numpy().tobytes()
    return dict(shape=list(t.shape),dtype="float32",sha256=sha(b),typed_sha256=data_sha256(t),b64=base64.b64encode(b).decode("ascii"))

@contextmanager
def temporary_exact(owner,name,original,wrapper):
    # No preexisting instance method override; check bound method and exact
    # class implementation. Delete only our own installed method on exit.
    current=getattr(owner,name)
    need(name not in vars(owner) and getattr(current,"__self__",None)is owner and getattr(current,"__func__",None)is original,"foreign existing method hook")
    setattr(owner,name,wrapper)
    try:yield
    finally:
        need(vars(owner).get(name)is wrapper,"observer method replaced unexpectedly")
        delattr(owner,name)

def codec_geometry(codec):
    need(type(codec)is Codec and type(codec.d_vec)is int and codec.d_vec==64 and type(codec.n_gamma_slots)is int and 1<=codec.n_gamma_slots<=6 and type(codec.bins_per_gamma)is int and 3<=codec.bins_per_gamma<=512 and codec.theta_period_ms==codec.n_gamma_slots*codec.bins_per_gamma and codec.theta_period_ms*64<=_MAX_CELLS and math.isfinite(codec.value_scale) and codec.value_scale>0,"bounded exact native codec")
    return dict(d_vec=64,n_gamma_slots=codec.n_gamma_slots,bins_per_gamma=codec.bins_per_gamma,
                theta_period_ms=codec.theta_period_ms,value_scale=float(codec.value_scale),supplied_role=codec.ROLE_SLOT_NAMES[0])

class CodecTape:
    """Actual codec invocations only. The lightweight component test invokes
    the real Flat transmission method on a codec-bearing fixture, not a Flat owner.
    """
    def __init__(self,owner,vector):
        self.owner=owner;self.codec=owner.temporal_codec;self.config=codec_geometry(self.codec)
        self.vector=vector;self.vector_pin=pack(vector,(64,));self.who=actor()
        need(owner.temporal_mode in ("normal","bypass"),"only normal/bypass diagnostic")
        self.mode=owner.temporal_mode;self.active=False;self.done=False
        self.encode_row=None;self.decode_row=None;self.decoded_vector=None
    def _check(self,frame):
        need(self.active and actor()==self.who and self.owner.temporal_codec is self.codec and frame.f_code is _TRANSMIT.__code__ and frame.f_locals.get("self")is self.owner,"foreign/stale codec invocation")
    @contextmanager
    def scope(self):
        need(not self.active and not self.done and actor()==self.who,"one-use codec tape")
        self.active=True;enc=self.codec.encode_roles_into_theta_spike_train;dec=self.codec.decode_roles_from_theta_spike_train
        role=self.config["supplied_role"];shape=(self.config["theta_period_ms"],64)
        @functools.wraps(enc)
        def encode(role_vectors):
            self._check(sys._getframe(1));need(self.mode=="normal"and self.encode_row is None and type(role_vectors)is dict and tuple(role_vectors)==(role,)and role_vectors[role]is self.vector and pack(role_vectors[role],(64,))==self.vector_pin,"actual exact supplied codec vector")
            raster,windows=enc(role_vectors)
            packet=pack(raster,shape)
            need(type(windows)is dict and windows.get(role)==(0,self.config["bins_per_gamma"]),"actual supplied role window")
            report=self.codec.last_encode_report
            need(report.get("supplied_roles")==[role]and type(report.get("event_count"))is int and report["event_count"]==int(raster.count_nonzero())==64,"actual one event per supplied neuron")
            self.encode_row=dict(raster=packet,supplied_event_count=report["event_count"],clipped_components=int(report["clipped_components"][role]),window=list(windows[role]))
            return raster,windows
        @functools.wraps(dec)
        def decode(raster,*,return_report=False):
            self._check(sys._getframe(1))
            need(self.mode=="normal"and self.encode_row is not None and self.decode_row is None and return_report is True,"actual one native decoder call")
            packet=pack(raster,shape)
            need(packet==self.encode_row["raster"],"normal codec encoded/decoded raster changed")
            decoded,report=dec(raster,return_report=return_report)
            need(type(decoded)is dict and role in decoded and type(report)is dict,"actual native codec result")
            rv=decoded[role];self.decoded_vector=rv
            detail=report["roles"][role]
            need(detail["available_neurons"]==64 and detail["extra_events"]==0 and detail["silent_neurons"]==0,"actual supplied role availability")
            self.decode_row=dict(raster=packet,decoded_role=pack(rv,(64,)),supplied_available=int(detail["available_neurons"]),supplied_extra=int(detail["extra_events"]))
            return decoded,report
        try:
            with temporary_exact(self.codec,"encode_roles_into_theta_spike_train",_ENCODE,encode),temporary_exact(self.codec,"decode_roles_from_theta_spike_train",_DECODE,decode):
                yield self
        finally:
            self.active=False;self.done=True
    def finish(self,out):
        need(self.done and actor()==self.who,"completed codec tape")
        packet=pack(out,(64,))
        if self.mode=="bypass":
            need(self.encode_row is None and self.decode_row is None and out is self.vector and packet==self.vector_pin,"exact bypass")
        else:
            need(self.encode_row is not None and self.decode_row is not None and packet==pack(F.normalize(self.decoded_vector.to(self.vector),dim=0),(64,)),"actual native normalized codec return")
        return dict(codec_mode=self.mode,codec_config=self.config,actual_role_vector=self.vector_pin,encoded_raster=None if self.encode_row is None else self.encode_row["raster"],decoded_raster=None if self.decode_row is None else self.decode_row["raster"],decoded_role=None if self.decode_row is None else self.decode_row["decoded_role"],encode_detail=None if self.encode_row is None else {k:v for k,v in self.encode_row.items()if k!="raster"},decode_detail=None if self.decode_row is None else {k:v for k,v in self.decode_row.items()if k not in ("raster","decoded_role")},token_input=packet)

def capture_mix(loc,vector):
    """Read the exact existing native caller's computed locals; no shadow
    source calls. Checking the already-computed arithmetic is detached."""
    need(all(k in loc for k in _VEC_KEYS) and loc["mesh_state"]is vector,"exact actual pre-codec object")
    need(type(loc.get("pos"))is int and loc["pos"]==0 and type(loc.get("prefix"))is list and len(loc["prefix"])==0,"first native position only")
    packets={("q" if k=="q_vec"else k):pack(loc[k],(64,)) for k in _VEC_KEYS}
    bases=loc.get("mesh_base_inputs")
    need(type(bases)is list and 1<=len(bases)<=4 and bases[0]is loc["syntax_query"],"actual native onset source mix")
    expected=[loc["syntax_query"]]+[loc[k]for k in ("readout_context","episodic_context","tdr_context")if float(loc[k].norm())>0]
    need(len(bases)==len(expected) and all(a is b for a,b in zip(bases,expected)),"actual base cue identities")
    # These are deterministic math on already observed tensors only. No
    # duplicate codec, no source generation, no additional physics.
    base=torch.stack([F.normalize(x.to(loc["q_vec"]),dim=0)for x in bases],dim=0).sum(dim=0)
    need(torch.equal(base,loc["mesh_base_state"]) and torch.equal(F.normalize(base+loc["apical_context"].to(loc["q_vec"]),dim=0),vector),"actual pre-codec mix equation")
    reson=loc.get("apical_resonance")
    need(type(reson) in (float,int)and math.isfinite(reson) and 0<=reson<=1,"actual apical cue resonance")
    need(torch.equal(F.normalize(loc["q_vec"]+loc["syntax_drive"],dim=0),loc["syntax_query"]),"actual syntax mix equation")
    status=loc.get("apical_trace_status");swr=loc.get("apical_swr_status");pole=loc.get("apical_pole_idx");available=loc.get("apical_cue_available");match=loc.get("apical_match_resonance")
    need(type(status)is str and type(swr)is str and (pole is None or (type(pole)is int and pole>=0)) and type(available)is bool and type(match)in (float,int)and math.isfinite(match),"actual apical metadata")
    cue=loc.get("cue")
    if available:need(type(cue)is torch.Tensor and cue.shape==(64,),"actual existing apical cue")
    else:need(cue is None,"absent actual apical cue")
    packets.update(apical_trace_status=status,apical_swr_status=swr,apical_pole_idx=pole,apical_cue_available=available,apical_match_resonance=float(match),apical_cue=None if cue is None else pack(cue,(64,)))
    packets.update(base_sources=[k for k in ("syntax_query","readout_context","episodic_context","tdr_context")if k=="syntax_query"or float(loc[k].norm())>0],apical_resonance=float(reson),q_typed_sha=packets["q"]["typed_sha256"])
    return packets

@contextmanager
def observe_source_residual(core,*,source_key,scope_id,episode_base_tick,owner_anchor):
    verify_source()
    need(type(core)is Flat and type(core._evaluation_depth)is int and core._evaluation_depth==1 and text_id(source_key)and text_id(scope_id)and valid_pin(owner_anchor)and type(episode_base_tick)is int and episode_base_tick>=0 and int(core.chemistry.tick)==episode_base_tick,"exact disposable read-only episode")
    need(getattr(core.spiking_language_loop,"learning_enabled",True)is False,"native read-only scope")
    who=actor();rows=[];active=True;pending=False
    original=core._transmit_temporal_vector
    @functools.wraps(original)
    def transmit(vector):
        nonlocal pending
        caller=sys._getframe(1)
        if caller.f_code is not _COMPONENT.__code__:
            # Other native transmissions are intentionally observed by the
            # original physical recorder, not interpreted as token positions.
            return original(vector)
        loc=caller.f_locals
        need(active and actor()==who and loc.get("self")is core and core._evaluation_depth==1,"foreign/stale transmission observer")
        if loc.get("pos")!=0:return original(vector)
        need(not pending and not rows,"one first-position transmission per episode")
        pending=True;before=int(core.chemistry.tick)
        try:
            mix=capture_mix(loc,vector);del loc,caller
            tape=CodecTape(core,vector)
            with tape.scope():out=original(vector)
            codec=tape.finish(out)
            after=int(core.chemistry.tick);need(before==after and before>=episode_base_tick,"transmission consumed physical clock")
            rows.append(dict(stage="source_residual_transmission",source_key=source_key,scope_id=scope_id,owner_anchor_claim=owner_anchor,source_current="UNASSESSED",source_claim=False,episode_base_tick=episode_base_tick,tick_before=before,tick_after=after,position=0,prefix_count=0,**mix,**codec,execution_permitted=False))
            return out
        finally:pending=False
    try:
        with temporary_exact(core,"_transmit_temporal_vector",_TRANSMIT,transmit):
            yield rows
            need(len(rows)==1 and not pending,"source transmission missing")
    finally:active=False
