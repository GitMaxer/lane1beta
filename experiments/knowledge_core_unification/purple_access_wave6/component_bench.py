"""Independent actual USNeuronPool four-tick component measurements, no Flat."""
import argparse,copy,hashlib,inspect,json,resource,time
from pathlib import Path
import torch
from ziwago.config import USNeuronCfg
from ziwago.core.neuron import USNeuronPool
from conditional_access import SourcePermit,AccessWindow,scoped_cap
SEEDS=(6211,6217,6221); COHORTS=('quiet','warmed','healthy','inhibited'); TAUS=(10.,20.,40.); AMPS=(.55,1.10,2.,3.2);N=24
SOURCE_SHA='2aea55af1c55538ac065a6a62f3f639542a212756cb2990bd6a9f841e01da90a'
TENSORS=('v_s','v_d','v_a','theta','refr','ca','energy','ado_i','allo','noise','m_gate','m_baseline','r_ip','ip_gain','theta_base','last_i_ff','last_i_fb','last_i_inh','last_i_inh_soma','last_i_inh_apical','down_phase_mask')
OUT=('s','v_s','v_s_pre_reset','v_d','v_a','rate_d','error','energy','ca','theta_eff')

def bytes_digest(seq):
    h=hashlib.sha256()
    for key,x in seq:
        h.update(key.encode()+b'\0');h.update(str(x.dtype).encode()+b'\0'+str(tuple(x.shape)).encode()+b'\0');h.update(x.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()
def state(p):
    return bytes_digest([(k,getattr(p,k))for k in TENSORS]),p.cum_total_ticks,len(p._spikes_hist),hasattr(p,'basal_rise_cap_ms')
def make(seed,cohort,tau,amp):
    g=torch.Generator().manual_seed(seed+int(tau)*19+int(amp*100)*13+COHORTS.index(cohort)*293)
    p=USNeuronPool(N,USNeuronCfg(stochastic=False,tau_d=tau));p.reset_state(1)
    heter=.75+.5*torch.rand((1,N),generator=g); z=torch.zeros_like(heter)
    baseline={'quiet':0.,'warmed':.8,'healthy':2.8,'inhibited':.8}[cohort]
    for i in range(8):p.step(heter*baseline,z,z)
    return p,heter*amp,z,z if cohort!='inhibited' else .7*heter

def run(case,mode,schedule=None,authority='qualified'):
    p,a,n,i=case;p=copy.deepcopy(p);before=state(p);owner=object();valid=[authority in ('qualified','revoke')]
    pmt=SourcePermit(owner,'measured-occurrence',1,'scope','source-role','source-class','stable-source-id','context-A','QUALIFIED'if authority!='conflict' else 'CONFLICT','OBSERVED'if authority!='unknown'else 'UNKNOWN')
    if authority=='missing':pmt=None
    window=AccessWindow(owner,pmt,0,lambda x,y:valid[0] and x is owner and y is pmt)if mode=='adaptive' else None
    outs=[];caps=[];events=[];ledger=[];ev_energy=[];vs=[];vd=[];theta=[];t0=time.perf_counter()
    for tick in range(4):
        if authority=='revoke' and tick==1:valid[0]=False
        if mode=='adaptive':d=window.next(owner,pmt,tick);cap=d.cap
        elif mode=='stock' or mode=='explicit20':cap=20
        elif mode=='always4':cap=4
        elif mode=='delayed':cap=20 if tick==0 else 4
        elif mode=='sham':cap=schedule[tick]
        else:raise ValueError(mode)
        if mode=='explicit20':p.basal_rise_cap_ms=20.;out=p.step(a,n,i);del p.basal_rise_cap_ms
        else:
            with scoped_cap(p,cap):out=p.step(a,n,i)
        assert torch.isfinite(out.s).all() and torch.all((out.s==0)|(out.s==1))
        count=int(out.s.sum().item());caps.append(cap);events.append(count);outs.append(bytes_digest([(k,getattr(out,k))for k in OUT]));ev_energy.append(float(out.energy.mean()));vs.append(float(out.v_s_pre_reset.mean()));vd.append(float(out.v_d.mean()));theta.append(float(out.theta_eff.mean()))
        if window:window.record(d,tick+1,count)
    # cum_total_ticks is the optional metabolic gate accounting, not an always-on physical clock.
    # Four actual completed .step calls and their bound returned outcomes are the component receipt.
    end=state(p);assert not end[-1] and len(outs)==len(events)==len(caps)==4
    if window:ledger=list(window.finish())
    return dict(mode=mode,authority=authority,caps=caps,spikes=events,first=next((k+1 for k,v in enumerate(events)if v),None),eventful=any(events),cap4=caps.count(4),outputs=outs,initial=before,terminal=end,energy_mean=ev_energy,soma_pre_reset=vs,basal=vd,theta=theta,ledger=ledger,elapsed_s=time.perf_counter()-t0)

def compare(a,b):return a['outputs']==b['outputs'] and a['terminal']==b['terminal'] and a['spikes']==b['spikes']
def main():
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True);args=cli.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    actual=hashlib.sha256(Path(inspect.getsourcefile(USNeuronPool)).read_bytes()).hexdigest();assert actual==SOURCE_SHA,(actual,SOURCE_SHA)
    rows=[];t=time.perf_counter()
    for cohort in COHORTS:
        for tau in TAUS:
            for amp in AMPS:
                group=[];cases=[]
                for seed in SEEDS:
                    case=make(seed,cohort,tau,amp);cases.append(case)
                    arms={m:run(case,m) for m in ('stock','explicit20','always4','delayed','adaptive')};assert compare(arms['stock'],arms['explicit20'])
                    for authority in ('conflict','unknown','missing','revoke'):
                        q=run(case,'adaptive',authority=authority);assert q['caps']==[20]*4 and compare(arms['stock'],q);arms[authority]=q
                    group.append(dict(seed=seed,cohort=cohort,tau=tau,amp=amp,arms=arms))
                for k,r in enumerate(group):
                    r['arms']['sham']=run(cases[k],'sham',schedule=group[(k+1)%3]['arms']['adaptive']['caps']);rows.append(r)
    args.out.write_text(json.dumps(dict(source_sha=actual,rows=rows,wall_s=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2,allow_nan=False))
if __name__=='__main__':main()
