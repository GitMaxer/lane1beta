"""Observation-only: native Lie-split compartment integration vs coupled linear solution.
The linear control deliberately disables spikes, noise, metabolism, NMDA and
active M current; this is not a G3 or general nonlinear reference.
"""
import json
from dataclasses import replace
import torch
from ziwago.config import USNeuronCfg
from ziwago.core.neuron import USNeuronPool

def run():
    dtype=torch.float64
    cfg=USNeuronCfg(stochastic=False,background_poisson_hz=0.0,theta=50.,
                    theta_homeostasis_limit=0.,k_atp=0.,k_girk=0.,
                    tau_d=10.,tau_d_apical=10.)
    gff=.5; ext=0.; horizon=4.
    gl,gd,ga,cm=cfg.g_l,cfg.g_d,cfg.g_a,cfg.c_m
    # State [V_S,V_D,V_A,1]. Constant driving force; tau_d == rise
    # constant because tau_d <=20. No nonlinear conductances in this control.
    a=torch.tensor([
        [-(gl+gd+ga)/cm,gd/cm,ga/cm,(gl*cfg.e_l+ext)/cm],
        [gd/(cm*cfg.tau_d),-(gl+gd+gff)/(cm*cfg.tau_d),0.,(gl*cfg.e_l+gff*cfg.e_exc)/(cm*cfg.tau_d)],
        [ga/(cm*cfg.tau_d_apical),0.,-(gl+ga)/(cm*cfg.tau_d_apical),gl*cfg.e_l/(cm*cfg.tau_d_apical)],
        [0.,0.,0.,0.]
    ],dtype=dtype)
    x0=torch.tensor([-68.,-60.,-66.,1.],dtype=dtype)
    exact=(torch.matrix_exp(a*horizon) @ x0)[:3]
    # Isolate the two native physical subflows. Matrix exponentials are
    # references for frozen linear coefficients, not a proposed G3 kernel.
    a_d=a.clone(); a_d[0,:]=0
    a_s=a.clone(); a_s[1:3,:]=0
    rows=[]
    for dt in (1.,.5,.25,.125,.0625):
        p=USNeuronPool(1,replace(cfg,dt=dt));p.reset_state(1,dtype=dtype)
        for name,val in zip(('v_s','v_d','v_a'),x0):getattr(p,name).fill_(val)
        zeros=torch.zeros(1,1,dtype=dtype); drive=torch.full_like(zeros,gff)
        for _ in range(round(horizon/dt)):
            out=p.step(drive,zeros,zeros)
            assert not bool(out.s.any()) and not bool(out.ca.any())
            assert bool((p.m_gate<=p.m_baseline).all()), 'M current active; linear comparison invalid'
        native=torch.stack([p.v_s.flatten()[0],p.v_d.flatten()[0],p.v_a.flatten()[0]])
        lie=torch.matrix_exp(a_s*dt) @ torch.matrix_exp(a_d*dt)
        half_d=torch.matrix_exp(a_d*dt*.5)
        strang=half_d @ torch.matrix_exp(a_s*dt) @ half_d
        y_lie=(torch.linalg.matrix_power(lie,round(horizon/dt)) @ x0)[:3]
        y_strang=(torch.linalg.matrix_power(strang,round(horizon/dt)) @ x0)[:3]
        assert float((native-y_lie).abs().max())<1e-9
        rows.append(dict(dt_ms=dt,native_mV=native.tolist(),max_abs_mV=float((native-exact).abs().max()),error_l2_mV=float(torch.linalg.vector_norm(native-exact)),lie_native_abs_mV=float((native-y_lie).abs().max()),strang_max_abs_mV=float((y_strang-exact).abs().max()),strang_l2_mV=float(torch.linalg.vector_norm(y_strang-exact))))
    return dict(horizon_ms=horizon,exact_mV=exact.tolist(),rows=rows)
if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
