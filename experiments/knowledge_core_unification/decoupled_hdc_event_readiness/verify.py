"""Independent structural checks for raw, paired readiness receipts."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from . import diagnostic as d
from experiments.knowledge_core_unification.decoupled_hdc_zap.verify_native import verify_row


def require(ok,message):
    if not ok: raise ValueError(message)


def verify(r):
    require(r['origin']=='actual_cpu_flat' and not r['production_enabled'] and r['native_skills_qualified']==0,'scope changed')
    gs=r['groups']; require(len(gs)==len(d.SEEDS)*len(d.ARMS),'owner count')
    require({(g['seed'],g['mode']) for g in gs}=={(s,a) for s in d.SEEDS for a in d.ARMS},'owner coverage')
    require(len({g['weight_sha'] for g in gs})==len(d.SEEDS),'weight fingerprints')
    total=frames=0;paired_first=matched_first=0;cla=[]
    for seed in d.SEEDS:
        require(len({g['initial_sha'] for g in gs if g['seed']==seed})==1,'birth mismatch')
    for g in gs:
        require(g['capture_parity'] and g['rollback'],'state/capture parity')
        probes=g['probes']; require(len(probes)==16,'probe coverage')
        require({(x['window'],x['prompt']) for x in probes}=={(w,d.baseline.prompt(k)) for w in d.WINDOWS for k in d.HELD},'probe plan')
        control=g['capture_control']; reference=next(x for x in probes if x['window']==4 and x['prompt']==control['prompt'])
        require(d.signature(reference)==d.signature(control),'capture parity raw')
        for q in g['train']+g['stage_a']+[control]+probes:
            total+=q['ticks'];verify_row(q,'tokens' in q)
        for q in probes:
            require(len(q['telemetry'])==len(q['physical']) and d._first(q)==q['first'],'derived first-event mismatch')
            for p,t in zip(q['physical'],q['telemetry']):
                rows=t['frames']; require(len(rows)==p['ticks']==q['window'],'dwell width');frames+=len(rows)
                require([f['tick'] for f in rows]==[f['tick'] for f in p['frames']],'frame clocks')
                require([sum(f['zone_spikes'][i] for f in rows) for i in range(len(p['zone_spikes']))]==p['zone_spikes'],'observed spikes')
                require(all(f['chemistry'] is None or f['chemistry']['tick']==f['tick'] for f in rows),'chemistry tick mismatch')
                require(sum(f['mesh_zonal_tags'] or 0 for f in rows)==sum(p['mesh_final_zone_counts']),'observed tags')
        # Verify initial evidence is comparable across the four dwell arms.
        for key in d.HELD:
            raw=[next(x for x in probes if x['window']==w and x['prompt']==d.baseline.prompt(key)) for w in d.WINDOWS]
            for x in raw[1:]:
                p=x['physical'][0];q=raw[0]['physical'][0]
                same=(x['ca3_query']==raw[0]['ca3_query'] and p['tick_start']==q['tick_start'] and
                      p['frames'][:4]==q['frames'] and (not x['readout'] and not raw[0]['readout'] or bool(x['readout'] and raw[0]['readout'] and x['readout'][0]['effective']==raw[0]['readout'][0]['effective'])))
                paired_first+=1;matched_first+=same
    require(total==r['primary_ticks'],'total physical ticks')
    require(d.summarize(gs)==r['aggregate'],'derived aggregate')
    return dict(owners=len(gs),verified_probes=sum(len(g['probes']) for g in gs),observed_frames=frames,total_ticks=total,
                exact_capture_parity=len(gs),matched_first_four_frames=matched_first,paired_prefixes=paired_first,
                production_enabled=False,scope='native diagnostic receipt consistency, not a trained skill')


def main():
    p=argparse.ArgumentParser();p.add_argument('receipt',type=Path);a=p.parse_args();print(json.dumps(verify(json.loads(a.receipt.read_text())),indent=2))

if __name__=='__main__':main()
