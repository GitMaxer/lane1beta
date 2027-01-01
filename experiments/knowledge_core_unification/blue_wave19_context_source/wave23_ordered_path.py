"""Opt-in post-CA3 path carrier candidate. Exact same ordered physical
preparation/motor/l5/SON for all arms; only persistent decoder query changes.
Matched tangent angle and norm, no expected token or role ID. The actual
historical source bank admits each constituent before composition.
"""
import contextlib
import numpy as np
import torch
from .wave23_ordered_skills import factorial
from .wave23_actual_path_geometry import carrier,UP,ANGLE
from .wave23_walsh_path import carrier as walsh_carrier,parameters as walsh_parameters
from ..blue_wave17_hypergraph.native_candidate import req,hasharray

GEOMETRY_SEED=11933  # prospective fresh projection, not a held-selected seed

@contextlib.contextmanager
def scoped(core,code,bank,mode,receipt):
    req(mode in ('common','weighted','wedge','role_block','symmetric_sham','walsh_wedge1'),'explicit path carrier experiment')
    C=type(core)
    rng=np.random.default_rng(GEOMETRY_SEED)
    R=rng.normal(size=(64,len(UP[0])))/np.sqrt(64);P=np.linalg.qr(rng.normal(size=(64,64)))[0];Q=np.linalg.qr(rng.normal(size=(64,64)))[0]
    wp=walsh_parameters(GEOMETRY_SEED)if mode=='walsh_wedge1'else None
    with factorial(core,code,bank,'AB_A',receipt):
        desc=C.__dict__['_decoder_query'];original=C._decoder_query
        def decoder(q_vec,poles):
            common=original(q_vec,poles)
            if not receipt or not receipt[-1].get('qualified')or len(poles)!=2:return common
            r=receipt[-1]
            a,b=[p.detach().cpu().contiguous().numpy().reshape(64).astype(float)for p in poles]
            if mode=='common':return common
            # Verify same actual ordered source bank reached decoder, not a
            # silently injected correct source value or post-hoc role label.
            req([hasharray(a),hasharray(b)]==r['ordered_sha'],'exact physical AB operands')
            z=walsh_carrier(a,b,mode,wp,ANGLE)if mode=='walsh_wedge1'else carrier(a,b,mode,R,P,Q)
            out=torch.as_tensor(z,dtype=common.dtype,device=common.device)
            c=common.detach().cpu().numpy().reshape(64).astype(float);v=out.detach().cpu().numpy().reshape(64).astype(float)
            angle=float(np.arccos(np.clip(c@v/(np.linalg.norm(c)*np.linalg.norm(v)),-1.,1.)))
            req(abs(angle-ANGLE)<1e-5 and abs(float(np.linalg.norm(v))-1)<1e-6,'matched actual native carrier angle and energy')
            r['path_carrier']=mode;r['path_seed']=GEOMETRY_SEED;r['path_angle']=angle;r['path_sha']=hasharray(v);r['path_common_sha']=hasharray(c)
            return out
        C._decoder_query=staticmethod(decoder)
        try:yield
        finally:C._decoder_query=desc
