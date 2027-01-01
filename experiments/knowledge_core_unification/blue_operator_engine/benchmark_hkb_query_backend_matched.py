"""FIT-only exact mathematical backend selection for sparse typed HKB frames.
Compares same chosen PreparedResonator against exact lease on held sources.
Different floating reduction order is not asserted bitwise across backends.
"""
import argparse,json,lzma,statistics
from pathlib import Path
from dataclasses import replace
from time import perf_counter_ns
import numpy as np
from .benchmark_hkb_query_lease import SEEDS,typed_fixture,controlled_gate,measure,req
from .engine import KnowledgeFrame,Bind,ZonePage
from .prepared import PreparedResonator
from .hkb_adaptive_path import pack_field

BACKENDS=('dense','event','direct','fft','auto','outer')

def candidate(prep,frame,backend):
    pages=tuple(ZonePage(replace(p.program,steps=tuple(replace(x,backend=backend)if isinstance(x,Bind)else x for x in p.program.steps)),p.memory,p.normalize_output,p.output_index)for p in prep._pages)
    return PreparedResonator(prep._bank,frame,pages)

def trial(seed):
    body,records,pairs,fit,cal,held,frames,base=typed_fixture(seed,counts=(4,4,8));rng=np.random.default_rng(seed+1971)
    fit_frames=[KnowledgeFrame(pack_field(p.before))for p in pairs[:len(fit)]]
    models={n:candidate(base,fit_frames[0],n)for n in BACKENDS}
    # No held frame or label used in choosing the measured calibration backend.
    panel=[(f,controlled_gate(t,4,rng))for f in fit_frames for t in range(6)]
    ref=[models['dense'].read(f,g,trace=False).values for f,g in panel]
    times={n:[[]for p in panel]for n in BACKENDS};max_error={n:0. for n in BACKENDS}
    for _ in range(7):
        for n in rng.permutation(BACKENDS):
            n=str(n)
            for i,(f,g)in enumerate(panel):
                t=perf_counter_ns();z=models[n].read(f,g,trace=False);times[n][i].append(perf_counter_ns()-t)
                err=float(np.max(np.abs(z.values-ref[i])));max_error[n]=max(max_error[n],err);req(err<2e-13,'mathematical sketch mismatch')
    scores={n:statistics.mean(statistics.median(t)/1000 for t in a)for n,a in times.items()};selected=min(scores,key=scores.get);prep=models[selected]
    out=dict(seed=seed,selected=selected,fit_only_backend_lat_us=scores,fit_only_max_abs_error=max_error,fit_frame_sha=[f.identity for f in fit_frames],fit_gate_panel=[g.tolist()for _,g in panel],fit_timing_ns=times,conditions=[])
    for hold in (1,4,12):
        seqs=[]
        for i in range(len(held)):
            seq=[]
            for t in range(12):
                j=(i+t//hold)%len(held);seq.append(dict(query=held[j].forward,frame=frames[j],g=controlled_gate(t,4,rng),segment=t//hold,source_event=held[j].ref.event,source_pins=held[j].pins))
            seqs.append(seq)
        out['conditions'].append(dict(hold=hold,trial=measure(body,prep,fit,cal,seqs,seed+hold)))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,default=Path(__file__).parent);a=p.parse_args();rows=[]
    for s in SEEDS:
        x=trial(s);rows.append(x);print(s,x['selected'],x['fit_only_backend_lat_us'],flush=True)
    data=dict(trials=rows,new_physical_ticks=0,scope='FIT-only backend choice, actual typed HKB held numerical/read parity, supersedes fixed dense comparator for typed latency claims')
    (a.folder/'hkb_query_lease_backend_matched_evidence.json.xz').write_bytes(lzma.compress(json.dumps(data,separators=(',',':'),allow_nan=False).encode(),preset=6))
    (a.folder/'hkb_query_lease_backend_matched_summary.json').write_text(json.dumps(dict(trials=[{**{k:v for k,v in x.items()if k not in ('conditions','fit_timing_ns','fit_gate_panel')},'conditions':[dict(hold=c['hold'],summary=c['trial']['summary'])for c in x['conditions']]}for x in rows],new_physical_ticks=0),indent=2))
if __name__=='__main__':main()
