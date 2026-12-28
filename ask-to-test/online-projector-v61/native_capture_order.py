"""Fresh material order task, fixed native teacher captures; RLS/delta exposure order sensitivity.
The capture order is fitted offline to exactly the same actual native features; not changing physical training chronology.
"""
from __future__ import annotations
import argparse,collections,json,tempfile
from pathlib import Path
import numpy as np
import torch
from tools.probes.deep_research_v_public_bpe import check_assets,construct,verify_codec
from ziwago.research.native_continual import SequenceCase,assert_disjoint_sequence_families,compute_projector_proposal,score_closed_loop
from ziwago.research.on_policy_rehearsal import capture_teacher_positions
from ziwago.research.online_projector import OnlineProjector
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
MATERIAL={'old':('stone','copper'),'new':('silver','gold')}
TRAIN=('First comes {a}; next comes {b}. Repeat the materials in order.','The list begins with {a}, followed by {b}. Name both materials.')
HOLDOUT=('Read {a} then {b}. What is the ordered material sequence?','A tray holds {a} before {b}. Say the two materials in order.')
def emit(x):print(json.dumps(x,allow_nan=False),flush=True)
def inventory(core,seed):
 out={};pairs=[]
 for stage,mats in MATERIAL.items():
  g=[]
  for split,templates in [('train',TRAIN),('holdout',HOLDOUT)]:
   cs=[]
   for j,t in enumerate(templates):
    fam=f'{seed}:{stage}:{split}:{j}';one=[]
    for orient in (0,1):
     a,b=mats if orient==0 else mats[::-1];p=t.format(a=a,b=b);ids=tuple(core.encode_text(f'{a} {b}'))+(core.eos_token_id,)
     assert len(ids)==3
     one.append(SequenceCase(f'{fam}:{orient}',fam,p,stage+'_'+split,ids))
    assert collections.Counter(core.encode_text(one[0].prompt))==collections.Counter(core.encode_text(one[1].prompt))
    cs.extend(one);pairs.append({'stage':stage,'split':split,'ids':[c.case_id for c in one]})
   g.append(tuple(cs))
  out[stage]=tuple(g)
 assert_disjoint_sequence_families(*(x for g in out.values()for x in g))
 return out,pairs
@torch.no_grad()
def run(assets,seed,full_vocab):
 with tempfile.TemporaryDirectory(prefix='actual_online_order_')as tmp:
  c=construct(assets,seed,Path(tmp),False)
  try:
   loop=c.spiking_language_loop
   if full_vocab:loop.ensure_tokens(list(range(50257)))
   cases,pairs=inventory(c,seed);codec=verify_codec(c,assets,cases)
   owner=c.export_runtime_state();digest=data_sha256(owner)
   emit({'stage':'owner','seed':seed,'runtime_source_sha':runtime_source_sha256(),'native_owner':digest,'vocab_size':len(loop.token_ids),'feature_dim':loop.d_features,'pairs':pairs,'codec':codec})
   caps={}
   for stage in ('old','new'):
    caps[stage]=[]
    for case in cases[stage][0]:
     cap,r=capture_teacher_positions(c,case);caps[stage].append(cap)
     emit({'stage':'capture','seed':seed,'domain':stage,'case_id':case.case_id,'feature_sha':data_sha256(cap.features),'eventful':len(cap.features),'eventless':cap.eventless_positions,'targets':cap.targets.tolist(),'physical_ticks':r['cost']['physical_acquisition_ticks']})
   assert data_sha256(c.export_runtime_state())==digest
   fwd=caps['old']+caps['new'];rev=list(reversed(fwd));alt=[x for pp in zip(caps['old'],caps['new'])for x in pp]
   x=torch.cat([cap.features for cap in fwd]);labels=torch.cat([cap.targets for cap in fwd])
   sv=torch.linalg.svdvals(x.double())
   emit({'stage':'feature_geometry','seed':seed,'rows':len(x),'singular_values':sv.tolist(),'relative_numeric_rank_1e-8':int((sv>sv[0]*1e-8).sum()),'exact_duplicate_feature_rows':len(x)-len({data_sha256(z)for z in x}),'unique_targets':sorted(set(labels.tolist()))})
   # No old/new physical changes between arms. Every arm sees same actual rows and support once.
   ridge=compute_projector_proposal(loop,fwd)['candidate']
   test=cases['old'][1]+cases['new'][1]
   order_variants={'chronological':fwd,'reverse_capture':rev,'alternating_capture':alt}
   for law,eta,order in [('ridge',1,'chronological')]+[(a,e,o)for a,e in [('rls',1),('delta',1),('delta',.25)]for o in order_variants]:
    c.load_runtime_state(owner,remove_missing_attributes=True);loop=c.spiking_language_loop
    assert data_sha256(c.export_runtime_state())==digest
    if law=='ridge':w=ridge;statebytes=w.numel()*w.element_size()
    else:
     op=OnlineProjector(loop.d_features,loop.token_ids,law,eta=eta)
     w=op.advance(loop,order_variants[order]);statebytes=op.state_bytes();assert op.observations==len(x)
    scores=x@w;actual_ridge_scores=x@ridge
    pred=torch.argmax(scores,dim=1);expected=torch.tensor([loop.token_ids.index(int(z))for z in labels])
    row={'stage':'fit','seed':seed,'law':law,'eta':eta,'order':order,'feature_receipts':[cap.case_id for cap in order_variants[order]],'W_sha':data_sha256(w),'max_W_delta_ridge':float((w-ridge).abs().max()),'max_fit_score_delta_ridge':float((scores-actual_ridge_scores).abs().max()),'teacher_argmax_correct':int((pred==expected).sum()),'state_bytes':statebytes,'observations':len(x)}
    emit(row);loop.w_projector.copy_(w)
    result=score_closed_loop(c,test,max_tokens=4)
    emit({'stage':'native_free','seed':seed,'law':law,'eta':eta,'order':order,'actual_rollout':result})
    del scores,actual_ridge_scores,w
    if law!='ridge':del op
   c.load_runtime_state(owner,remove_missing_attributes=True);assert data_sha256(c.export_runtime_state())==digest
   emit({'stage':'seed_summary','seed':seed,'exact_final_owner_restore':True})
  finally:c.close()
def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[1451,1453]);p.add_argument('--full-vocab',action='store_true');a=p.parse_args()
 check_assets(a.assets);torch.set_num_threads(1)
 emit({'stage':'start','source_commit':'2fcc1ea34b8f0e5875744caece6acfcbc2eb381f','seeds':a.seeds,'full_vocab':a.full_vocab,'scope':'Same actual teacher capture multiset, fit order only, no changed native training chronology.'})
 for s in a.seeds:run(a.assets,s,a.full_vocab)
 emit({'stage':'summary','status':'complete'})
if __name__=='__main__':main()
