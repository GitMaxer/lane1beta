"""Recompute the existing Coincidence grounded trace from verified native frames.

No physical replay, token score injection, decoder change, or fabricated tick.
Array-order diagnostic is separately labelled; never fed to native runtime.
"""
from pathlib import Path
import argparse,json
import numpy as np
import torch
import torch.nn.functional as F
from ziwago.cortex.moe_cortex import ZoneEventFrame
from ziwago.cognition.language.speech_trace import grounded_zone_trace
from verify_wave import load,array

def tensor(b):
    a=array(b)
    return torch.from_numpy(a.copy()) if a is not None else None

def reconstruct(rows):
    # All fields consumed by grounded_zone_trace are the exact captured
    # bytes. Omit chemistry object: only its zone_state bytes were recorded
    # and this particular trace function does not consume that tensor.
    return tuple(ZoneEventFrame(tick_id=r['tick'],active_zone_ids=tuple(r['active']),
        zone_weights=tensor(r['zone_weights']),spikes_by_zone=tensor(r['spikes']),
        mesh_activity=tensor(r['mesh']),mesh_winner_zones=tensor(r['proposals']),
        mesh_final_source=tensor(r['final_source']),zone_afferents=tensor(r['actual_afferents']))
        for r in rows)

def extract(rows):
    fs=reconstruct(rows)
    n=fs[0].zone_afferents.shape[0];w=fs[0].zone_afferents.shape[-1];p=fs[0].mesh_activity.shape[-1]
    exact=grounded_zone_trace(fs,n_zones=n,width=w,bins=len(fs),expected_population=p)
    pooled=grounded_zone_trace(fs,n_zones=n,width=w,bins=4,expected_population=p)
    u=F.normalize(pooled.sum(dim=(0,1)),dim=0)
    # Pure array permutation outside any physical or decoder call. Sum
    # collapses time/zone even if exact ordered trace differs.
    reverse=torch.cat([exact[:4],exact[4:].flip(0)])
    original_sum=exact.double().sum(dim=(0,1));reordered_sum=reverse.double().sum(dim=(0,1))
    return dict(raw=exact,pool=pooled,u=u,
                ordered_reverse_l2=float((exact-reverse).norm()),
                sum_reverse_l2=float((original_sum-reordered_sum).norm()))

def analyze(folder):
    result=[]
    for path in sorted(folder.glob('*_raw.json.xz')):
        stem=path.name.split('_')[0];p=folder/(stem+'.json')
        if not p.exists():p=folder/(stem+'.json.xz')
        meta=load(p)
        if meta['registered_vocab']!=50257:continue
        rows=load(path)
        for c,rc in zip(meta['cases'],rows,strict=True):
            arms=c['arms'];a=rc['arms']
            if 'balanced_relative' in arms:x,y='balanced_relative','balanced_permuted'
            else:x,y='relative','permuted_amplitude'
            frames=[a[k]['captures'][0]['final']['frames'] for k in (x,y)]
            r,s=map(extract,frames)
            same={k:all(f[k]==g[k] for f,g in zip(*frames,strict=True))
                  for k in ('mesh','final_source','spikes','actual_afferents','zone_weights','chemistry')}
            result.append(dict(seed=meta['seed'],key=c['key'],arms=[x,y],same=same,
                actual_grounded_trace_l2=float((r['raw']-s['raw']).norm()),
                native_4bin_grounded_l2=float((r['pool']-s['pool']).norm()),
                native_normalized_sum_l2=float((r['u']-s['u']).norm()),
                afferent_block_direction_cosine=float(torch.dot(r['u'],s['u'])),
                ordered_reverse_l2=r['ordered_reverse_l2'],sum_reverse_l2=r['sum_reverse_l2'],
                score_hash_different=arms[x]['predictions'][0]['score']!=arms[y]['predictions'][0]['score'],
                features_hash_different=arms[x]['predictions'][0]['features']!=arms[y]['predictions'][0]['features']))
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);a.output.write_text(json.dumps(analyze(a.folder),indent=2,allow_nan=False))
