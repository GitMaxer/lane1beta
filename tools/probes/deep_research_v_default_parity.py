#!/usr/bin/env python3
"""Compare default tiny native fixture across two checkout processes.

Run this same script with --checkout BASE and --checkout BRANCH; compare JSON.
Only documented process-local apical-cache identity/pointer slots are masked.
No checkpoint, corpus, optimization or physical performance claim.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random
import sys
import numpy as np
import torch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkout',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    root=args.checkout.resolve()
    sys.path[:0]=[str(root),str(root/'tests')]
    from test_v19_spiking_language import tiny_core
    from ziwago.organism.trainer_handoff import data_sha256
    torch.set_num_threads(1)
    def fingerprint(core):
        state=core.export_runtime_state()
        stamp=state.get('core',{}).get('_apical_episode_cache',{}).get('memory_stamp',{})
        count=0
        for entry in stamp.get('items',[]):
            items=entry['items']
            if len(items)==6:
                if not isinstance(items[1],int) or not isinstance(items[2],int):
                    raise ValueError('unexpected cache identity schema')
                items[1]=0;items[2]=0;count+=2
            elif len(items)!=2 or items[1] is not None:
                raise ValueError('unexpected cache stamp schema')
        return data_sha256(state),count
    rows=[]
    for seed in range(42,47):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        core=tiny_core()
        core.dendritic_plateau_readout._ensure_token_col(1)
        core.spiking_language_loop.ensure_tokens([1])
        q=torch.randn(64);q=q/q.norm()
        with core.evaluation_context():
            for position in range(3):
                ids,logits,out,l5=core._language_token_distribution(q,[1]*position,position,use_tdr=False)
                state,count=fingerprint(core)
                rows.append({'seed':seed,'position':position,'tokens':ids,
                             'scores':data_sha256(logits),'state':state,
                             'pointer_slots_normalized':count,'context':data_sha256(core._last_mesh_context),
                             'events':float(out.spike_count_window.sum()),'l5':data_sha256(l5)})
    args.output.write_text(json.dumps(rows,sort_keys=True,indent=2)+'\n',encoding='utf-8')
    return 0


if __name__=='__main__': raise SystemExit(main())
