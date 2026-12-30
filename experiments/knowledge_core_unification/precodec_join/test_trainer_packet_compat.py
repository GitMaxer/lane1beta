"""Independent exact trainer V2 emitted packet compatibility, no Flat owner."""
from types import SimpleNamespace
import hashlib
from pathlib import Path
import torch
from torch.nn import functional as F
import source_residual_observer as observer
from precodec_audit import verify,join_call
from fixtures import panel,OWNER
PIN='1aed3652d1eb3c902579f1af536fb957723f6dc6efa803ac0b0239490be98a4f'

def sample(mode,apical):
    g=torch.Generator().manual_seed(6477);q=F.normalize(torch.randn(64,generator=g),dim=0);syn=torch.randn(64,generator=g)*.01;drive=syn*.2;syntax=F.normalize(q+drive,dim=0);read=torch.randn(64,generator=g)*.04;episodic=torch.zeros_like(q);tdr=torch.randn(64,generator=g)*.03;cue=q if apical else None;res=.27 if apical else 0.;ac=F.normalize(cue,dim=0)*res if apical else torch.zeros_like(q);base_inputs=[syntax,read,tdr];base=torch.stack([F.normalize(x,dim=0)for x in base_inputs]).sum(0);mix=F.normalize(base+ac,dim=0)
    loc=dict(q_vec=q,syntax_context=syn,syntax_drive=drive,syntax_query=syntax,readout_context=read,episodic_context=episodic,tdr_context=tdr,apical_context=ac,mesh_base_state=base,mesh_state=mix,pos=0,prefix=[],mesh_base_inputs=base_inputs,apical_resonance=res,apical_trace_status='unique'if apical else 'disabled',apical_swr_status='trace_fallback_unavailable'if apical else 'inactive',apical_pole_idx=0 if apical else None,apical_cue_available=apical,apical_match_resonance=res)
    if cue is not None:loc['cue']=cue
    m=observer.capture_mix(loc,mix);o=SimpleNamespace(temporal_mode=mode,temporal_codec=observer.Codec(n_gamma_slots=1,bins_per_gamma=81));tape=observer.CodecTape(o,mix)
    with tape.scope():out=observer._TRANSMIT(o,mix)
    c=tape.finish(out)
    row=dict(stage='source_residual_transmission',source_key='actual-component-fixture',scope_id='compat',owner_anchor_claim=OWNER,source_current='UNASSESSED',source_claim=False,execution_permitted=False,episode_base_tick=10,tick_before=12,tick_after=12,position=0,prefix_count=0,**m,**c)
    return row,q

def test_exact_trainer_emitted_normal_and_bypass_compatible():
    assert hashlib.sha256(Path(observer.__file__).read_bytes()).hexdigest()==PIN
    for mode in ('normal','bypass'):
        for apical in (False,True):
            row,q=sample(mode,apical);r=verify(row);assert r['mix']['exact_fp32_mix']and r['codec']['exact'];p,a=panel(row,q);j=join_call(row,p,a);assert j['join']['source_current']=='UNASSESSED'and not j['execution_permitted']
