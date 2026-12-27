"""Wave 35: conditional value horizon versus exhaustive real native CPU Mesh.
All ticks run, even after advisory acceptance; no training/runtime bypass.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from .adaptive_horizon import HeldMesh, HeldWindow

ROOT = Path(__file__).resolve().parents[3]
H = 64
MEAN_TOL, PEAK_TOL = .001, .005
SEEDS = (35, 59, 101, 131)
SIZES = (8, 32, 128)
ACH = (0., .5, 2.)
WINDOW = HeldWindow(0, H, H, None, True, True, True, "optional_value_only")


def metrics(mesh, states, **extra):
    stop = H
    receipt = None
    naive = H
    for t in range(1, H):
        x = states[t]
        if naive == H:
            residual = np.abs(x - states[t-1])
            if residual.mean() <= MEAN_TOL and residual.max() <= PEAK_TOL:
                naive = t
        if receipt is None:
            decision = mesh.advise(x, t, WINDOW, enabled=True)
            if decision.allow:
                stop, receipt = t, decision
    def future(t):
        delta = np.abs(np.asarray(states[t:]) - states[t])
        return float(delta.mean(axis=1).max()), float(delta.max())
    mean, peak = future(stop)
    naive_mean, naive_peak = future(naive)
    if receipt is not None:
        assert mean <= receipt.mean_l1_bound + 1e-12
        assert peak <= receipt.linf_bound + 1e-12
    assert mean <= MEAN_TOL and peak <= PEAK_TOL
    return dict(stop_tick=stop, proposed_optional_ticks=H-stop,
                observed_mean=mean, observed_peak=peak,
                mean_bound=receipt.mean_l1_bound if receipt else None,
                peak_bound=receipt.linf_bound if receipt else None,
                naive_tick=naive, naive_mean=naive_mean, naive_peak=naive_peak,
                naive_violation=naive_mean>MEAN_TOL or naive_peak>PEAK_TOL, **extra)


def reference(seed, n, ach):
    rng = np.random.default_rng(seed)
    t = rng.integers(0,n,(n,3))
    w = rng.uniform(.1,1,(n,3))
    w /= w.sum(axis=1,keepdims=True)
    z = rng.uniform(.05,1,n)*(rng.random(n)<.3)
    r = min(.92,.7*(.75+.5*ach))
    mesh = HeldMesh(t,w,z,r)
    states = [rng.uniform(0,2,n)]
    for _ in range(H):
        states.append(mesh.step(states[-1]))
    return metrics(mesh, states, seed=seed, n=n, ach=ach, retention=r)


def native(seed,n,ach,torch,Owner,Snapshot):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0,2,n).astype(np.float32)
    spikes = torch.tensor((rng.random((2,1,n))<.25)*rng.uniform(.1,1,(2,1,n)),
                          dtype=torch.float32)
    zone_weights = torch.tensor([.55,.45])
    zone_state = torch.tensor([[1.,0.,0.],[1.,0.,0.]])
    owner = Owner(2,n,seed=seed,connections_per_source=3)
    probe = Owner(2,n,seed=seed,connections_per_source=3)
    def chemistry(t):
        return Snapshot(tick_id=t,phase="awake",global_state={"ach":ach,"p_release":1.},
                        zone_state=zone_state.clone())
    for name in ("zone_targets","zone_connection_weights","recurrent_targets",
                 "recurrent_connection_weights"):
        assert torch.equal(getattr(owner,name),getattr(probe,name))
    probe.population_state = torch.zeros(1,n)
    out = probe.integrate(spikes,zone_weights,chemistry(0),0)
    z = out.activity[0].detach().cpu().numpy().copy()
    mesh = HeldMesh(owner.recurrent_targets.tolist(),
                    owner.recurrent_connection_weights.tolist(),z,
                    out.recurrent_retention,arithmetic="fp32_assumed")
    initial_targets = owner.recurrent_targets.clone()
    initial_weights = owner.recurrent_connection_weights.clone()
    owner.population_state = torch.tensor(x).view(1,-1)
    states = [x.astype(np.float64)]
    source, traces, recurrent_traces = [], [], []
    step_error = 0.
    step_error_fraction = 0.
    for t in range(H):
        expected = mesh.step(states[-1])
        out = owner.integrate(spikes,zone_weights,chemistry(t),t,capture_eligibility=True)
        a = out.activity[0].detach().cpu().numpy().astype(np.float64)
        states.append(a)
        diff = np.abs(expected-a)
        assert np.all(diff <= mesh.eta+1e-12)
        step_error = max(step_error,float(diff.max()))
        step_error_fraction = max(step_error_fraction,float((diff/mesh.eta).max()))
        assert out.recurrent_retention == mesh.r
        source.append(out.final_source.detach().clone())
        traces.append(out.zonal_eligibility.detach().clone())
        recurrent_traces.append(out.recurrent_eligibility.detach().clone())
    assert owner.total_steps==H and owner.total_updates==0
    assert probe.total_steps==1 and probe.total_updates==0
    assert torch.equal(owner.recurrent_targets,initial_targets)
    assert torch.equal(owner.recurrent_connection_weights,initial_weights)
    row = metrics(mesh, states, seed=seed, n=n, ach=ach,retention=mesh.r,
                  full_native_ticks=owner.total_steps, probe_ticks=probe.total_steps,
                  steps_skipped=0, step_error=step_error,step_error_fraction=step_error_fraction)
    s = row["stop_tick"]-1
    row.update(source_changes_max=max(int((v!=source[s]).sum()) for v in source[s:]),
               zonal_trace_change_max=max(float((v-traces[s]).abs().max()) for v in traces[s:]),
               recurrent_trace_change_max=max(float((v-recurrent_traces[s]).abs().max())
                                              for v in recurrent_traces[s:]))
    return row


def event_control():
    t = [[0],[1]]
    w = [[1.],[1.]]
    quiet = HeldMesh(t,w,[0.,0.],.7)
    pulse = HeldMesh(t,w,[1.,0.],.7)
    x = np.zeros(2)
    counterfactual = quiet.advise(x,1,WINDOW,enabled=True)
    event = HeldWindow(0,H,H,16,True,True,True,"optional_value_only")
    guard = quiet.advise(x,1,event,enabled=True)
    changed = pulse.step(x)
    assert counterfactual.allow and not guard.allow and guard.reason=="scheduled_event"
    assert np.abs(changed-x).max()>PEAK_TOL
    return {"quiet_advisory":counterfactual.allow,"scheduled_event_veto":guard.reason,
            "late_pulse_peak_difference":float(np.abs(changed-x).max())}


def summarize(rows):
    return {"cases":len(rows),"admitted":sum(r["stop_tick"]<H for r in rows),
            "total_ticks":H*len(rows),
            "proposed_optional_ticks":sum(r["proposed_optional_ticks"] for r in rows),
            "proposed_optional_fraction":sum(r["proposed_optional_ticks"] for r in rows)/(H*len(rows)),
            "peak_observed_mean":max(r["observed_mean"] for r in rows),
            "peak_observed_peak":max(r["observed_peak"] for r in rows),
            "naive_violations":sum(r["naive_violation"] for r in rows),
            "max_naive_peak":max(r["naive_peak"] for r in rows),
            "by_ach":[{"ach":a,"retention":next(r["retention"] for r in rows if r["ach"]==a),
                       "mean_stop_tick":float(np.mean([r["stop_tick"] for r in rows if r["ach"]==a]))}
                      for a in ACH]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-only",action="store_true")
    args = parser.parse_args()
    pure = [reference(s,n,a) for s in SEEDS for n in SIZES for a in ACH]
    report = {"scope":"conditional optional value observation; no native tick skip",
              "horizon":H,"mean_tolerance":MEAN_TOL,"peak_tolerance":PEAK_TOL,
              "reference":summarize(pure),"reference_cases":pure,"event_control":event_control()}
    if not args.reference_only:
        sys.path.insert(0,str(ROOT))
        import torch
        from ziwago.cortex.moe_cortex import CorticalSynapticMesh,MeshChemicalSnapshot
        torch.set_num_threads(1)
        rows = [native(s,n,a,torch,CorticalSynapticMesh,MeshChemicalSnapshot)
                for s in SEEDS for n in SIZES for a in ACH]
        summary = summarize(rows)
        summary.update(full_native_ticks=sum(r["full_native_ticks"] for r in rows),
                       probe_ticks=sum(r["probe_ticks"] for r in rows),
                       actual_ticks_skipped=sum(r["steps_skipped"] for r in rows),
                       max_step_error=max(r["step_error"] for r in rows),
                       max_step_error_fraction=max(r["step_error_fraction"] for r in rows),
                       source_change_cases=sum(r["source_changes_max"]>0 for r in rows),
                       zonal_trace_change_cases=sum(r["zonal_trace_change_max"]>0 for r in rows),
                       recurrent_trace_change_cases=sum(r["recurrent_trace_change_max"]>0 for r in rows))
        report.update(native=summary,native_cases=rows)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
