"""Actual Flat input, contextual/lexical acquisition with branch preservation.
CPU only, original assets, no physical ticks, no decoder/old hooks.
Native input produces the actual A->B packet where calibrated. Reference
inputs in the same HKB fixture are explicitly separate.
"""
import argparse,json,random,time
from pathlib import Path
from dataclasses import asdict
from hashlib import sha256
import numpy as np
import torch
from ..vsa2_stage3.native_input import ROOT,ASSETS,extract,clocks
from ..vsa2_stage3.corpus import TRIADS
from ..vsa2_stage3.producer import normalized
from ..vsa2_stage3.distributed import hashparts
from .concepts import MODES,fit,lexical,interpret
from .corpus import training_rows,scenes,paired_scenes,role_scenes,multi_scenes
from .hkb_fixture import load_hkb,run as joint_run,run_multi
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256

def assessment(results,expected):
    n=len(expected);correct=sum(p['admitted'] and p['axis']*4+p['state']==e for p,e in zip(results,expected))
    accepted=sum(p['admitted'] for p in results)
    return dict(n=n,reviewed=sum(e>=0 for e in expected),accepted=accepted,correct=correct,wrong=accepted-correct,
                raw_correct=sum(p['axis']*4+p['state']==e for p,e in zip(results,expected)),
                precision=correct/accepted if accepted else None,
                covered_axes=len({e//4 for p,e in zip(results,expected) if p['admitted'] and p['axis']*4+p['state']==e}))

def assess_scene(i,expected):
    complete=i.complete;pred=[[(c[0],tuple(c[1])) for c in h.cells] for h in i.hypotheses]
    wanted=[[(axis,TRIADS[state]) for axis,state in b] for b in expected]
    correct_cells=sum(sum(c in w for c in p) for p,w in zip(pred,wanted))
    num=sum(len(w) for w in wanted);admit=sum(len(p) for p in pred)
    exact=complete and pred==wanted
    return dict(complete=complete,exact=exact,correct_cells=correct_cells,accepted_cells=admit,total_cells=num,wrong_cells=admit-correct_cells,
                branch_masses_preserved=abs(sum(h.mass for h in i.hypotheses)-1)<1e-12)

def run(seed,fp):
    torch.set_num_threads(1);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    if any(sha256((ROOT/'data'/'gpt2'/p).read_bytes()).hexdigest()!=h for p,h in ASSETS.items()):raise RuntimeError('BPE asset mismatch')
    core=Flat(ROOT,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        if set(core._id_to_token_raw)!=set(range(50257)) or core.temporal_mode!='normal':raise RuntimeError('native input')
        start=clocks(core);t0=time.monotonic();cache={};tok=events=0
        def feature(text):
            nonlocal tok,events
            if text not in cache:
                f,n,e=extract(core,text);l=lexical(text,core.encode_text(text))
                cache[text]={'stock64':f['stock64'],'ordered256':f['ordered256'],'lexical1536':l,
                             'hybrid1792':np.r_[np.sqrt(.3)*normalized(f['ordered256']),np.sqrt(.7)*l]}
                tok+=n;events+=e
            return cache[text]
        rows=list(training_rows())
        if len(set(r['text'] for r in rows))!=len(rows):raise RuntimeError('duplicate raw group')
        for q in rows:feature(q['text'])
        print(seed,'native atomic rows',len(rows),flush=True)
        fit_rows=[r for r in rows if r['split']=='fit'];cal=[r for r in rows if r['split'].startswith('cal_')]
        assert not {r['group'] for r in fit_rows}&{r['group'] for r in cal}
        held=[r for r in rows if r['split'].startswith('held_')]
        assert not ({r['group'] for r in fit_rows+cal}&{r['group'] for r in held})
        scene_rows=list(scenes(seed));pair_rows=list(paired_scenes())+list(multi_scenes());role_rows=list(role_scenes(seed))
        for _,bb,_ in scene_rows+pair_rows+role_rows:
            for b in bb:
                for s in b.spans:
                    if s.text in cache: # exact duplicated source clause across held branch contexts is not permitted
                        raise RuntimeError('raw source overlap: '+s.text)
                    feature(s.text)
        y=lambda r:r['axis']*4+r['state'] if r['axis']>=0 else -1
        models={};results={};fixtures={}
        for arm in MODES:
            arr=lambda rs:np.stack([feature(r['text'])[arm] for r in rs])
            p=fit(arr(fit_rows),np.array([y(r) for r in fit_rows]),[r['group'] for r in fit_rows],
                  arr(cal),np.array([y(r) for r in cal]),arm);models[arm]=p
            sections={}
            for split in ('cal_novel','cal_comp','cal_ood','held_novel','held_ood'):
                rr=[r for r in rows if r['split']==split]
                pp=[p.classify(feature(r['text'])[arm]) for r in rr]
                sections[split]=assessment(pp,[y(r) for r in rr])
                if split.startswith('held_'):
                    for r,pr in zip(rr,pp):
                        fp.write(json.dumps(dict(stage='native_atomic',seed=seed,arm=arm,id=r['id'],group=r['group'],expected=y(r),source_sha=hashparts(r['text']),proposal=pr),allow_nan=False)+'\n')
            ss=[];ps={}
            for sid,bb,exp in scene_rows+pair_rows:
                i=interpret(bb,p,lambda s:feature(s)[arm]);r=assess_scene(i,exp)
                fp.write(json.dumps(dict(stage='native_scene',seed=seed,arm=arm,id=sid,expected=exp,interpretation=asdict(i),metrics=r),allow_nan=False)+'\n')
                if sid.startswith('held-scene'):ss.append(r)
                else:ps[sid]=i
            role_exact=role_admit=0
            for sid,bb,exp in role_rows:
                i=interpret(bb,p,lambda s:feature(s)[arm]);obs=tuple((c[0],c[3]) for c in i.hypotheses[0].cells)
                ok=i.complete and obs==exp
                role_exact+=ok;role_admit+=i.complete
                fp.write(json.dumps(dict(stage='native_role_binding',seed=seed,arm=arm,id=sid,expected=exp,interpretation=asdict(i),correct=ok),allow_nan=False)+'\n')
            fixtures[arm]=ps
            results[arm]=dict(model_pin=p.pin,threshold=p.threshold,weight_bytes=p.coef.nbytes,sections=sections,roles=dict(n=len(role_rows),complete=role_admit,exact=role_exact),
               scenes=dict(n=len(ss),complete=sum(x['complete'] for x in ss),exact=sum(x['exact'] for x in ss),
                  total_cells=sum(x['total_cells'] for x in ss),accepted_cells=sum(x['accepted_cells'] for x in ss),
                  correct_cells=sum(x['correct_cells'] for x in ss),wrong_cells=sum(x['wrong_cells'] for x in ss),
                  masses_preserved=sum(x['branch_masses_preserved'] for x in ss)))
            print(seed,arm,'novel',sections['held_novel'],'scenes',results[arm]['scenes'],flush=True)
        # Predeclared hybrid producer; never select arm according to held results.
        joint=joint_run(seed,fixtures['hybrid1792']);multi=run_multi(seed,fixtures['hybrid1792'])
        end=clocks(core)
        if start!=end:raise RuntimeError('unexpected physical tick')
        return dict(seed=seed,device='cpu',torch=torch.__version__,runtime=runtime_package_sha256(ROOT),bpe=ASSETS,
            encoded_observations=len(cache),token_observations=tok,temporal_codec_events=events,clocks_before=start,clocks_after=end,
            fit_axes=64,fit_rows=len(fit_rows),cal_rows=len(cal),new_novel_rows=len([r for r in rows if r['split']=='held_novel']),
            active_runtime_hooks=False,physical_training=False,arms=results,joint=joint,multi_joint=multi,seconds=time.monotonic()-t0)
    finally:core.close()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[8311,8317]);a=p.parse_args()
    res=[]
    with load_hkb(),a.raw.open('x') as fp:
        for seed in a.seeds:
            res.append(run(seed,fp));fp.flush();a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
