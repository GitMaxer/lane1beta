"""Synthetic observed packet fixtures from actual pinned standalone codec only."""
import torch,base64,hashlib
from torch.nn import functional as F
from ziwago.cortex.genesis_engine import ThetaGammaSpikingPhaseMultiplexer as Codec
from ziwago.organism.trainer_handoff import data_sha256
from precodec_audit import pack,sha
OWNER=sha(b'fixed-synthetic-owner')
def make_row(q,*,mode='normal',source='case-1',scope='scope-1',direct_apical=False,readout=None,tdr=None,episodic=None):
    z=torch.zeros_like(q);syntax=F.normalize(q,dim=0);readout=z if readout is None else readout;tdr=z if tdr is None else tdr;episodic=z if episodic is None else episodic
    base_sources=['syntax_query'];base_inputs=[syntax]
    for k,t in (('readout_context',readout),('episodic_context',episodic),('tdr_context',tdr)):
        if float(t.norm())>0:base_sources.append(k);base_inputs.append(t)
    base=torch.stack([F.normalize(t,dim=0)for t in base_inputs]).sum(0);cue=q if direct_apical else None;res=.3 if direct_apical else 0.;apical=F.normalize(cue,dim=0)*res if direct_apical else z;mesh=F.normalize(base+apical,dim=0)
    codec=Codec(n_gamma_slots=1,bins_per_gamma=81);role=codec.ROLE_SLOT_NAMES[0];cfg=dict(d_vec=64,n_gamma_slots=1,bins_per_gamma=81,theta_period_ms=81,value_scale=.5,supplied_role=role)
    if mode=='normal':
        enc,windows=codec.encode_roles_into_theta_spike_train({role:mesh});dec,report=codec.decode_roles_from_theta_spike_train(enc,return_report=True);rv=dec[role];out=F.normalize(rv,dim=0);er=pack(enc);detail=report['roles'][role];en=dict(supplied_event_count=codec.last_encode_report['event_count'],clipped_components=codec.last_encode_report['clipped_components'][role],window=list(windows[role]));de=dict(supplied_available=detail['available_neurons'],supplied_extra=detail['extra_events']);dr=pack(enc);decoded=pack(rv)
    else:out=mesh;er=dr=decoded=en=de=None
    row=dict(stage='source_residual_transmission',source_key=source,scope_id=scope,owner_anchor_claim=OWNER,source_current='UNASSESSED',source_claim=False,execution_permitted=False,episode_base_tick=10,tick_before=12,tick_after=12,position=0,prefix_count=0,q=pack(q),syntax_context=pack(z),syntax_drive=pack(z),syntax_query=pack(syntax),readout_context=pack(readout),episodic_context=pack(episodic),tdr_context=pack(tdr),apical_context=pack(apical),mesh_base_state=pack(base),mesh_state=pack(mesh),base_sources=base_sources,apical_resonance=res,q_typed_sha=data_sha256(q),apical_trace_status='unique'if direct_apical else 'disabled',apical_swr_status='trace_fallback_unavailable'if direct_apical else 'inactive',apical_pole_idx=0 if direct_apical else None,apical_cue_available=direct_apical,apical_match_resonance=res,apical_cue=pack(cue)if cue is not None else None,codec_mode=mode,codec_config=cfg,actual_role_vector=pack(mesh),encoded_raster=er,decoded_raster=dr,decoded_role=decoded,encode_detail=en,decode_detail=de,token_input=pack(out))
    return row

def raw(t):return pack(t,typed=False)
def raw_from_packet(p):return {k:p[k]for k in ('shape','dtype','sha256','b64')}
def int_raw(t):
    b=t.contiguous().numpy().tobytes();return dict(shape=list(t.shape),dtype='int64',sha256=sha(b),b64=base64.b64encode(b).decode())
def panel(row,q):
    tok=raw_from_packet(row['token_input']);r=raw(q);read=torch.linspace(-1,1,516,dtype=torch.float32);scores=torch.zeros(50257);scores[1]=1;sb=scores.numpy().tobytes();spikes=torch.tensor([[[1.,0.,0.,0.]],[[0.,0.,0.,0.]]]);weights=torch.tensor([1.,0.]);final=torch.tensor([[0,-2,-1,-1]],dtype=torch.int64)
    phys=[dict(stage='physical',before=tick-1,tick=tick,prep=tick<=12,position=None if tick<=12 else 0,input=raw(q)if tick<=12 else tok,active=[0],weights=raw(weights),spikes=raw(spikes),final=int_raw(final))for tick in range(11,17)]
    events=[dict(stage='selected_query',q=r,poles=[r],indices=[0]),*phys,dict(stage='decoder_component',tick=16,pos=0,prefix=[],q=r,presented=tok,read=raw(read))]
    scoped=[dict(stage='scoped_selected_row',source=row['source_key'],row=0,selected_sha=data_sha256(q),candidate_rows=[0],authority=True),dict(stage='scoped_apical',source=row['source_key'],row=row['apical_pole_idx'],trace_status=row['apical_trace_status'],actual_syntax_query_sha=row['syntax_query']['typed_sha256'])]
    ranks=[dict(position=0,prefix=[],eventful=True,full_vocabulary_count=50257,score_f32_sha256=sha(sb),score_f32_b64=base64.b64encode(sb).decode(),winner=1,feature_sha256=data_sha256(read))];receipts=[dict(position=0,prefix=[],tick_before=12,tick_after=16,physical_frame_ticks=[13,14,15,16],eventful=True)]
    return dict(key=row['source_key'],owner_after=row['owner_anchor_claim'],events=events,scoped=scoped,ranks=ranks,receipts=receipts,actual=dict(physical_ticks=6)),dict(stage='authority_check',key=row['source_key'],eligible=[0],selected=[0],apical=[])
