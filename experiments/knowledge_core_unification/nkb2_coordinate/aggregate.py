"""Compact aggregate only; do not publish source bytes, tokens or tensors."""
from __future__ import annotations
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np

SEEDS=(28461,28463)
MODES=('observe','CB','swap_CB','flat','gram_CB')

def stats(rows):
    ds=[r for w in rows for r in w.get('deliveries',[])]
    frames=[f for w in rows for f in w.get('frames',[])]
    return dict(windows=len(rows),frame_rows=len(frames),deliveries=len(ds),nonzero_doses=sum(r['dose']>0 for r in ds),
                different_afferents=sum(r['base']!=r['afferent'] for r in ds),dose=sum(r['dose'] for r in ds),
                source_doses=sum(r['dose']>0 and r['record']=='source' for r in ds),page_doses=sum(r['dose']>0 and r['record']!='source' for r in ds),
                operator_calls=sum(w['operator_calls'] for w in rows))


def same_schedule(a,b):
    def s(x):return [(w['position'],r['tick']-w['start'],r['zone'],r['lane_count'],r['dose'])for w in x for r in w['deliveries']]
    x,y=s(a),s(b)
    return bool(x) and len(x)==len(y) and all(j[:4]==k[:4] and abs(j[4]-k[4])<=.05*max(j[4],k[4],1e-12) for j,k in zip(x,y))


def first_window(a,b):
    """Only compare initial same-parent, same-prefix read, no later divergent history."""
    if not a.get('windows') or not b.get('windows'):return None
    x,y=a['windows'][0],b['windows'][0]
    if x['position']!=0 or y['position']!=0 or x['start']!=y['start']:return None
    fx={r['tick']:r for r in x['frames']};fy={r['tick']:r for r in y['frames']};shared=sorted(fx.keys()&fy.keys())
    pairs=[(fx[t],fy[t]) for t in shared]
    dx={(r['tick'],r['zone']):r for r in x['deliveries']};dy={(r['tick'],r['zone']):r for r in y['deliveries']}
    delivery_pairs=[(dx[k],dy[k]) for k in sorted(dx.keys()&dy.keys())]
    rx=a.get('result',{}).get('rows',[]);ry=b.get('result',{}).get('rows',[])
    return dict(same_ca3=x['ca3']==y['ca3'],shared_ticks=len(shared),shared_deliveries=len(delivery_pairs),
                distinct_geometry_deliveries=sum(p['geometry']!=q['geometry'] for p,q in delivery_pairs),
                distinct_afferent_deliveries=sum(p['afferent']!=q['afferent'] for p,q in delivery_pairs),
                same_base_deliveries=sum(p['base']==q['base'] for p,q in delivery_pairs),same_route_ticks=sum(p['active']==q['active'] for p,q in pairs),
                different_spike_ticks=sum(p['spikes']!=q['spikes'] for p,q in pairs),different_mesh_ticks=sum(p['mesh']!=q['mesh'] for p,q in pairs),
                different_mesh_source_ticks=sum(p['final_source']!=q['final_source'] for p,q in pairs),
                decoder_input_distinct=bool(rx and ry and rx[0]['x']['sha']!=ry[0]['x']['sha']),score_distinct=bool(rx and ry and rx[0]['scores_sha']!=ry[0]['scores_sha']),
                delivered_schedule_dose_matched=same_schedule([x],[y]))


def prefix_panel(a,b):
    """Only common lexical prefix; later physiology may differ by intervention."""
    if not a.get('result') or not b.get('result'):return []
    x,y=a['result']['rows'],b['result']['rows'];out=[]
    for i,(p,q) in enumerate(zip(x,y)):
        if p['position']!=i or q['position']!=i:break
        px,qx=[np.frombuffer(bytes.fromhex(r['x']['data']),dtype=r['x']['dtype']).astype(float) for r in (p,q)]
        delta=float(np.linalg.norm(px-qx));scale=max(float(np.linalg.norm(px)),float(np.linalg.norm(qx)),1e-12)
        # Pinned CoincidenceLanguageLoop compact feature coordinates. This is
        # post-decoder_input evidence; no claim of unmeasured dendrite voltage.
        blocks={'afferent':(0,64),'history':(64,128),'transition':(128,384),'population':(384,512),'rates':(512,516)}
        block_l2={k:float(np.linalg.norm(px[lo:hi]-qx[lo:hi])) for k,(lo,hi) in blocks.items()} if px.shape==qx.shape==(516,) else {}
        out.append(dict(position=i,block_l2=block_l2,decoder_distinct=p['x']['sha']!=q['x']['sha'],score_distinct=p['scores_sha']!=q['scores_sha'],delta_l2=delta,relative_l2=delta/scale,
                        same_selection=p['selected']==q['selected'],both_eventful=p['native_eventful'] and q['native_eventful']))
        if p['selected']!=q['selected']:break
    return out


def aggregate_seed(base,path,smoke):
    d=json.loads(base.read_text()) if base.exists() else {}
    r=json.loads(path.read_text()) if path.exists() else {}
    s=json.loads(smoke.read_text()) if smoke.exists() else {}
    b={k:d[k] for k in ('status','physical_ticks','speech_attempts','fit_gate','final_margin','preserved_margin','B_rest_rollback_exact','target_length','shared_first') if k in d}
    b['score_rows']=sum(len(x['rows'])for x in d.get('fit',{}).values())+sum(len(x['raw']['rows'])for x in d.get('held',{}).values());b['teach_ticks']=sum(x['ticks'] for x in d.get('training',[]));b['held']={k:dict(n=len(v['cases']),complete=sum(bool(x['completed'])for x in v['cases'])) for k,v in d.get('held',{}).items()}
    b['initial_A_qualified']=d.get('A_gate',{}).get('qualified',False);b['old_at_B_qualified']=d.get('old_at_B',{}).get('qualified',False)
    q={k:r[k] for k in ('status','physical_ticks','gram_residual','field_cosines','private_runtime_checkpoint') if k in r};q['receiver_qualified']=r.get('qualification',{}).get('completed',False)
    q['bank_exact']=r.get('bank_initial') is not None and r.get('bank_initial')==r.get('bank_final');q['modes']={};q['paired_initial']={};q['paired_prefix']={}
    by={(a['case_id'],a['mode']):a for a in r.get('attempts',[])}
    for m in MODES:
        arms=[a for a in r.get('attempts',[]) if a['mode']==m];rows=[w for a in arms for w in a.get('windows',[])]
        q['modes'][m]=dict(planned=4,attempted=len(arms),completed=sum(bool(a.get('completed')) for a in arms),failed=sum('error'in a for a in arms),ticks=sum(a['ticks'] for a in arms),elapsed_seconds=sum(a['elapsed_seconds'] for a in arms),
                        score_rows=sum(len(a.get('result',{}).get('rows',[]))for a in arms),
                        rollback=sum(bool(a.get('rollback_exact')) for a in arms),same_decoder_rows=sum(bool(a.get('same_decoder_rows')) for a in arms),same_scores=sum(bool(a.get('same_score_rows')) for a in arms),**stats(rows))
        if m=='observe':continue
        for control in ('observe','CB'):
            if control==m:continue
            pairs=[first_window(by[(a['case_id'],control)],a) for a in arms if (a['case_id'],control) in by]
            pairs=[p for p in pairs if p is not None]
            key=m+'_vs_'+control
            q['paired_initial'][key]=dict(pairs=len(pairs),**{k:sum(p[k] for p in pairs) for k in pairs[0]} if pairs else {})
            prefixes=[p for a in arms if (a['case_id'],control) in by for p in prefix_panel(by[(a['case_id'],control)],a)]
            q['paired_prefix'][key]={str(i):dict(n=len([p for p in prefixes if p['position']==i]),**{k:sum(p[k] for p in prefixes if p['position']==i) for k in ('decoder_distinct','score_distinct','same_selection','both_eventful','delta_l2','relative_l2')},block_l2={k:sum(p['block_l2'].get(k,0.)for p in prefixes if p['position']==i) for k in ('afferent','history','transition','population','rates')}) for i in sorted({p['position'] for p in prefixes})}
    v={k:s[k] for k in ('status','physical_ticks','pages') if k in s};v['bank_exact']=s.get('bank_before') is not None and s.get('bank_before')==s.get('bank_after');v['acquisition_status']=dict(Counter(a['status'] for a in s.get('training',[])));v['native_updates']=sum(a['updates'] for a in s.get('training',[]));v['modes']={a['mode']:dict(ticks=a['ticks'],elapsed_seconds=a['elapsed_seconds'],score_parity=a['score_parity'],score_rows=len(a['result']['rows']),natural_eos=sum(bool(r['learned_eos'])for r in a['result']['report']['rows']),**stats(a['windows'])) for a in s.get('reads',[])}
    return dict(baseline=b,source_transport=q,coordinate_transport=v)


def main():
    p=argparse.ArgumentParser();p.add_argument('--private',type=Path,required=True);p.add_argument('--geometry',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--margin',type=Path);a=p.parse_args()
    r=dict(base='5ea4a3a269727281ff765782e7d5ad7544fd349d',seeds=list(SEEDS),raw_private=True,geometry=json.loads(a.geometry.read_text()) if a.geometry.exists() else None,native={str(s):aggregate_seed(a.private/f'{s}.json',a.private/f'{s}-receiver.json',a.private/f'{s}-smoke.json')for s in SEEDS})
    if a.margin is not None:r['margin_replay']=json.loads(a.margin.read_text())
    a.out.write_text(json.dumps(r,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
