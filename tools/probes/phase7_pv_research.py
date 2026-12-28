"""Detached PR19 excess-only feedforward PV clamp on actual physical owner.

Never changes production source. Uses literal hash-pinned column step with one
explicit scoped insertion, instrumented stock control, no learning/commit.
"""
from contextlib import contextmanager
import ast,hashlib,json,math,resource,textwrap
from pathlib import Path
import torch
from nightlab_native_fixtures import fixture
from ziwago.cortex import column as cc
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.organism.trainer_handoff import data_sha256

PIN='2549eabdf52c2d0f5de52ab55d3d549289972e08fc38ceea773405fdd57a046a'
AMPLITUDES={'low_drive':.001,'normal':.1,'burst':1.0,'silent':.1}
FIXED_ARMS={'stock':(0.,0.),'dc_0.5':(.5,0.),'excess_1_0.5':(.5,1.),'excess_1.5_1':(1.,1.5),'excess_2_1.5':(1.5,2.)}

@contextmanager
def scoped_clamp(gain,threshold,*,observe=True):
    if (type(gain) not in (int,float) or type(threshold) not in (int,float)
            or not math.isfinite(gain) or not math.isfinite(threshold) or min(gain,threshold)<0):
        raise ValueError('Explicit finite nonnegative PV threshold and gain required')
    raw=Path(cc.__file__).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=PIN:raise RuntimeError('column source not qualified')
    rows=[]
    if not observe:
        if gain!=0:raise ValueError('literal stock only')
        yield rows;return
    tree=ast.parse(raw.decode());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='CorticalColumn')
    node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='step')
    # Use original source exactly, insert PR19 rule at the original boundary.
    source=ast.get_source_segment(raw.decode(),node);source=textwrap.dedent('    '+source)
    marker='    g_pv = (pv_drive @ self.w_pv_in) * pv_targets\n'
    assert source.count(marker)==1
    source=source.replace(marker,marker+'''    _pv_base = g_pv
    _pv_drive = g_ampa.detach().clamp_min(0.0).mean(dim=-1, keepdim=True)
    _pv_shunt = torch.zeros_like(_pv_drive)
    if _research_gain != 0.0:
        _pv_excess = torch.relu(_pv_drive - _research_threshold) if _research_threshold > 0.0 else _pv_drive
        _pv_shunt = _pv_excess * _research_gain
        g_pv = g_pv + _pv_shunt
''')
    marker='    g_gaba_pv = (g_pv * ei_scale).clamp(0.0, 5.0)\n'
    assert source.count(marker)==1
    source=source.replace(marker,marker+'''    _research_rows.append(dict(zone=str(self.name), drive=float(_pv_drive.mean()),
        drive_max=float(_pv_drive.max()), shunt=float(_pv_shunt.mean()),
        effective_added_gaba=float((g_gaba_pv-(_pv_base*ei_scale).clamp(0.,5.)).mean())))
''')
    namespace=dict(vars(cc));namespace.update(_research_gain=float(gain),_research_threshold=float(threshold),_research_rows=rows)
    exec(compile(source,'<detached-pv-research>','exec'),namespace)
    prior=cc.CorticalColumn.step;cc.CorticalColumn.step=namespace['step']
    try:yield rows
    finally:cc.CorticalColumn.step=prior


def run(seed,regime,gain,threshold,*,observe=True,windows=6):
    c=fixture(seed,capacitance=.1,ff_strength=2.,dwell=3)
    try:
        l=SpikingLanguageLoop(c.moe_cortex,seed=seed+1);c.spiking_language_loop=l;l.ensure_tokens(list(range(32)));l.learning_enabled=False
        if regime=='silent':
            for col in c.moe_cortex.columns:col.pyr.theta.copy_(col.pyr.theta_base+1e6)
        initial=data_sha256(c.export_runtime_state());atp0=c.chemistry.zone_atp.clone()
        x=torch.ones(64)*AMPLITUDES[regime];ticks=[];selections=[];score_hash=[];frame_hash=[];eventful=[]
        with scoped_clamp(gain,threshold,observe=observe) as observations:
            for i in range(windows):
                out=c.life.present(c,x,plastic_override=False,hippocampal_learning_override=False,route_lock_ids=[0,1]);out.language_onset=True
                scores=l.predict(out,l.token_ids);event=bool(l.last_spike_nonzero);eventful.append(event)
                selections.append(int(scores.argmax()) if event else None);score_hash.append(data_sha256(scores))
                for f in out.zone_event_frames:
                    active=f.active_zone_ids
                    rates=[float(f.spikes_by_zone[z].float().mean()) for z in active]
                    ticks.append(dict(tick=f.tick_id,rates=rates,spikes=int(torch.count_nonzero(f.spikes_by_zone)),
                                      zonal_winners=int((f.mesh_final_source>=0).sum()),mesh_activity=float(f.mesh_activity.mean())))
                frame_hash.append(data_sha256(export_runtime_tree(out.zone_event_frames)))
        allrates=[r for t in ticks for r in t['rates']]
        return dict(seed=seed,regime=regime,gain=gain,threshold=threshold,initial=initial,final=data_sha256(c.export_runtime_state()),
                    ticks=ticks,observations=observations,spikes=sum(t['spikes'] for t in ticks),peak_rate=max(allrates,default=0.),
                    burst_zone_ticks=sum(r>.5 for r in allrates),eventful=sum(eventful),selection=selections,
                    score_sha256=score_hash,frame_sha256=frame_hash,atp_delta=(c.chemistry.zone_atp-atp0).tolist(),
                    final_local_energy=[float(col.pyr.energy.mean()) for col in c.moe_cortex.columns])
    finally:c.close()


def main():
    # Predeclared rule: choose 10% above maximum stock normal drive on seed17;
    # evaluate the unchanged threshold on two separate seeds, not optimize it.
    cal=run(17,'normal',0.,0.)
    threshold=1.1*max(r['drive_max'] for r in cal['observations'])
    arms={**FIXED_ARMS,'calibrated_gain1':(1.,threshold)}
    rows=[]
    for seed in (17,29,53):
        for regime in AMPLITUDES:
            literal=run(seed,regime,0.,0.,observe=False)
            values={name:run(seed,regime,*arm) for name,arm in arms.items()}
            stock=values['stock']
            assert all(stock[k]==literal[k] for k in ('initial','final','frame_sha256','score_sha256','selection','atp_delta'))
            assert all(v['initial']==stock['initial'] for v in values.values())
            rows.append(dict(seed=seed,regime=regime,arms=values))
    # Separate prespecified lower gain frontier, select on calibration seed
    # only if all six decisions survive and >50%-spiking ticks decrease.
    gains=(.01,.025,.05,.1,.25)
    stock=next(row['arms']['stock'] for row in rows if row['seed']==17 and row['regime']=='burst')
    sweep=[run(17,'burst',gain,threshold) for gain in gains]
    admissible=[arm for arm in sweep if arm['eventful']==stock['eventful'] and arm['burst_zone_ticks']<stock['burst_zone_ticks']]
    chosen=max(admissible,key=lambda arm:arm['gain'])['gain'] if admissible else None
    holdout=[]
    if chosen is not None:
        for seed in (29,53,71):
            for regime in ('normal','burst','silent'):
                base=run(seed,regime,0.,0.);candidate=run(seed,regime,chosen,threshold)
                assert base['initial']==candidate['initial']
                holdout.append(dict(seed=seed,regime=regime,stock=base,candidate=candidate))
    fresh_gain1=[]
    for regime in ('normal','burst','silent'):
        base=run(71,regime,0.,0.);candidate=run(71,regime,1.,threshold)
        assert base['initial']==candidate['initial']
        fresh_gain1.append(dict(seed=71,regime=regime,stock=base,candidate=candidate))
    print(json.dumps(dict(calibration_seed=17,calibrated_threshold=threshold,rows=rows,
                         lower_gain_sweep=sweep,selected_gain=chosen,holdout=holdout,
                         fresh_gain1=fresh_gain1,maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))

if __name__=='__main__':main()
