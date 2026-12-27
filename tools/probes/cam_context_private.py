"""Private exact disposable context/frontier probe, no live installation."""
from __future__ import annotations
import argparse
import importlib
import json
from pathlib import Path
from ziwago.evaluation.native_generation_probe import GenerationCase
from ziwago.research.cam_fork_eval import ForkPair
from ziwago.research.cam_context_frontier import run_context_frontier


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--factory',required=True)
    p.add_argument('--anchor',required=True,type=Path);p.add_argument('--anchor-receipt',required=True,type=Path);p.add_argument('--pairs',required=True,type=Path)
    p.add_argument('--modes',nargs='+',default=['native','residual05','residual1','raw','cue_half','residual1_cue_half','late1','angle1'])
    p.add_argument('--swaps',nargs='*',default=['native','residual1']);p.add_argument('--max-tokens',type=int,default=16)
    p.add_argument('--physical-ticks',type=int,default=16384);p.add_argument('--seconds',type=float,default=300.)
    p.add_argument('--disposable',action='store_true',required=True);p.add_argument('--out',required=True,type=Path)
    a=p.parse_args(argv)
    if a.out.exists() or a.out.is_symlink():p.error('Refusing to overwrite an existing report')
    module,sep,name=a.factory.partition(':')
    if not sep or not module or not name or ':' in name:p.error('Require trusted local module:factory')
    factory=getattr(importlib.import_module(module),name)
    if not callable(factory):p.error('Receiver factory must be callable')
    rows=json.loads(a.pairs.read_text(encoding='utf-8'));pairs=[]
    if not isinstance(rows,list) or not 1<=len(rows)<=64:p.error('Require bounded pair array')
    for r in rows:
        if not isinstance(r,dict) or set(r)!={'pair_id','family_id','stop','go'}:p.error('Invalid pair schema')
        def case(v):
            if (not isinstance(v,dict) or set(v)!={'case_id','family_id','prompt','accepted'} or not isinstance(v['accepted'],list)
                    or len(v['accepted'])!=1 or any(not isinstance(x,str) or not x.strip() for x in (v['case_id'],v['family_id'],v['prompt'],v['accepted'][0]))):p.error('Invalid unambiguous GenerationCase schema')
            return GenerationCase(**{**v,'accepted':tuple(v['accepted'])})
        pairs.append(ForkPair(r['pair_id'],r['family_id'],case(r['stop']),case(r['go'])))
    report=run_context_frontier(factory(),pairs,anchor_path=a.anchor,anchor_receipt=json.loads(a.anchor_receipt.read_text(encoding='utf-8')),
                        disposable=a.disposable,max_tokens=a.max_tokens,max_physical_ticks=a.physical_ticks,max_seconds=a.seconds,modes=a.modes,swap_modes=a.swaps)
    with a.out.open('x',encoding='utf-8') as f:json.dump(report,f,ensure_ascii=False,allow_nan=False,indent=2)
    print(report['status'])


if __name__=='__main__':main()
