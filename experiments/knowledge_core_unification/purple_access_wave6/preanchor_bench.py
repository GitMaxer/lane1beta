"""Fresh actual small-native source-anchor/motor prep distinction; no Flat."""
import argparse,copy,hashlib,inspect,json,resource,time
from pathlib import Path
import torch
from ziwago.config import USNeuronCfg
from ziwago.core.neuron import USNeuronPool
from conditional_access import SourcePermit,AccessWindow,scoped_cap
from trajectory_access import PhysicalFrame
from preanchor_access import PrepReceipt,PreanchorWindow,EarlyWindow
from component_bench import state,bytes_digest,SOURCE_SHA,OUT,compare
SEEDS=(6299,6301,6311,6317);COHORTS=('constant','onset_burst','late_ramp','alternating_inhibition');TAUS=(10.,20.,40.);AMPS=(.75,1.5,2.8);N=24

def make(seed,cohort,tau,amp):
    g=torch.Generator().manual_seed(seed+int(tau)*19+int(amp*100)*13+COHORTS.index(cohort)*293)
    p=USNeuronPool(N,USNeuronCfg(stochastic=False,tau_d=tau));p.reset_state(1)
    heter=.55+.9*torch.rand((1,N),generator=g); z=torch.zeros_like(heter)
    prep={'constant':.45,'onset_burst':0.,'late_ramp':.9,'alternating_inhibition':1.4}[cohort]
    for _ in range(6):p.step(heter*prep,z,z)
    alpha=[.35,.9,1.8,2.7][int(torch.randint(4,(1,),generator=g))];beta=[.35,.9,1.8,2.7][int(torch.randint(4,(1,),generator=g))]
    anchor=(heter*alpha,z,z);motor=(torch.roll(heter,1,1)*beta,z,z)
    profile={'constant':(1.,1.,1.,1.),'onset_burst':(1.7,1.,.55,.25),'late_ramp':(.25,.55,1.0,1.7),'alternating_inhibition':(1.5,.4,1.5,.4)}[cohort]
    inhib={'constant':(.05,.05,.05,.05),'onset_burst':(.0,.10,.25,.35),'late_ramp':(.3,.15,.05,.0),'alternating_inhibition':(.65,.05,.65,.05)}[cohort]
    stimuli=[(heter*amp*v*(.75+.5*torch.rand((1,N),generator=g)),z,torch.full_like(z,h)*(.6+.8*torch.rand((1,N),generator=g)))for v,h in zip(profile,inhib)]
    return p,anchor,motor,stimuli,alpha,beta

def frame(owner,tick,out):
    gap=(out.v_s_pre_reset-out.theta_eff).flatten();basal=out.v_d.flatten();assert len(gap)==len(basal)==N
    assert torch.isfinite(out.s).all() and torch.all((out.s==0)|(out.s==1))
    return PhysicalFrame(owner,tick,tuple(range(N)),(True,)*N,tuple(bool(x)for x in out.s.flatten().tolist()),tuple(float(x)for x in gap.tolist()),tuple(float(x)for x in basal.tolist()))

def run(case,mode,schedule=None,authority='qualified'):
    p,anchor_input,motor_input,stimuli,alpha,beta=case;p=copy.deepcopy(p);owner=p;before=state(p);valid=[authority in ('qualified','revoke')]
    permit=SourcePermit(owner,'measured-occurrence',1,'scope','source-role','source-class','stable-source-id','ctx','QUALIFIED'if authority!='conflict'else 'CONFLICT','OBSERVED'if authority!='unknown'else 'UNKNOWN')if authority!='missing'else None
    a=p.step(*anchor_input);b=p.step(*motor_input);ar=PrepReceipt('SOURCE_ANCHOR',permit,frame(owner,7,a));br=PrepReceipt('MOTOR',None,frame(owner,8,b));actual_prep=tuple(bytes_digest([(k,getattr(x,k))for k in OUT])for x in (a,b));prestate=state(p)
    if authority=='revoke':valid[0]=False
    current=lambda x,y:valid[0] and x is owner and y is permit
    w=PreanchorWindow(owner,permit,8,current,ar,br)if mode=='preanchor'else EarlyWindow(owner,permit,8,current)if mode=='early'else AccessWindow(owner,permit,8,current)if mode=='adaptive'else None
    outputs=[];caps=[];events=[];energy=[];t0=time.perf_counter()
    for tick,(x,y,z) in enumerate(stimuli):
        if w:d=w.next(owner,permit,8+tick);cap=d.cap
        elif mode=='stock':cap=20
        elif mode=='always4':cap=4
        elif mode=='sham':cap=schedule[tick]
        else:raise ValueError(mode)
        with scoped_cap(p,cap):out=p.step(x,y,z)
        f=frame(owner,9+tick,out);count=sum(f.spike);caps.append(cap);events.append(count);outputs.append(bytes_digest([(k,getattr(out,k))for k in OUT]));energy.append(float(out.energy.mean()))
        if w:w.record(d,9+tick,count)
    end=state(p);assert not end[-1] and len(outputs)==4
    return dict(mode=mode,authority=authority,caps=caps,spikes=events,first=next((k+1 for k,v in enumerate(events)if v),None),eventful=any(events),cap4=caps.count(4),outputs=outputs,initial=before,prestate=prestate,prep_outputs=actual_prep,anchor_spikes=sum(ar.frame.spike),motor_spikes=sum(br.frame.spike),anchor_amp=alpha,motor_amp=beta,terminal=end,energy_mean=energy,ledger=list(w.finish())if w else [],elapsed_s=time.perf_counter()-t0)

def main():
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True);args=cli.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    actual=hashlib.sha256(Path(inspect.getsourcefile(USNeuronPool)).read_bytes()).hexdigest();assert actual==SOURCE_SHA
    rows=[];t=time.perf_counter()
    for cohort in COHORTS:
        for tau in TAUS:
            for amp in AMPS:
                group=[];cases=[]
                for seed in SEEDS:
                    case=make(seed,cohort,tau,amp);cases.append(case)
                    arms={m:run(case,m)for m in ('stock','always4','early','adaptive','preanchor')}
                    for authority in ('conflict','unknown','missing','revoke'):
                        q=run(case,'preanchor',authority=authority);assert q['caps']==[20]*4 and compare(arms['stock'],q);arms[authority]=q
                    assert all(x['prep_outputs']==arms['stock']['prep_outputs']and x['prestate']==arms['stock']['prestate']for x in arms.values())
                    group.append(dict(seed=seed,cohort=cohort,tau=tau,amp=amp,arms=arms))
                for k,r in enumerate(group):
                    r['arms']['sham']=run(cases[k],'sham',schedule=group[(k+1)%4]['arms']['preanchor']['caps']);assert r['arms']['sham']['prep_outputs']==r['arms']['stock']['prep_outputs'];rows.append(r)
    args.out.write_text(json.dumps(dict(source_sha=actual,rows=rows,wall_s=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2,allow_nan=False))
if __name__=='__main__':main()
