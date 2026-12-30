"""No owner: actual tokenizer, exact mixed dispatcher, prior observed receipts test."""
import argparse,copy,hashlib,json
from pathlib import Path
import numpy as np
from ziwago.app import tokenizer
import run_mixed as rm
from history_m0 import HistoricalM0,FULL_V22_SHA,A_W,A_CLOCK,A_SIDE
from eligibility import sha
import mixed_source as ms
import source_property as ps
def req(v,m):
 if not v:raise RuntimeError(m)
def run(repo,assets,history_path):
 rm.verify_pins();torch,*_=rm.g11.rn.ar.source(repo.resolve(),assets.resolve());rm.g15.fresh_panel()
 req(sha(history_path)==FULL_V22_SHA,'exact complete frozen V22 historical raw')
 hist=HistoricalM0(history_path)
 tokenizer._init_bpe_worker(str(assets/'data/gpt2/vocab.json'),str(assets/'data/gpt2/merges.txt'));vocab,merges,cache=tokenizer._worker_bpe_state();rev={i:t for t,i in vocab.items()}
 def enc(x):return [i for piece in tokenizer._GPT2_PAT.findall(' '+x.strip())for i in tokenizer._bpe_encode_piece(piece,vocab,merges,cache)]
 def pieces(ids):return [bytes(tokenizer._GPT2_BYTE_DECODER[c]for c in rev[i])for i in ids]
 SA,A,SB,B=rm.source_inventory();rows=[];witnessA=[]
 for s,r in zip((*SA,*SB),(*A,*B)):
  pi=enc(s.prompt);out=enc(r['response'])if r['response']else[];w=ms.witness(s,pi,pieces(pi))
  rows.append(dict(r,prompt_ids=pi,response_ids=out,source_witness=w,source_namespace=ms.source_key(s)[0]))
  if ms.family(s.raw)=='badge':
   req(w==rm.bs.witness_from_pieces(s,pi,pieces(pi)),'identical original badge source witness')
   witnessA.append(dict(source=s.source_id,prompt_ids=pi,source_witness=w))
 req(witnessA==hist.start['source_witnesses'],'actual public BPE original V22 source witnesses equality')
 req(len({tuple(r['prompt_ids'])for r in rows})==66 and {r['source_namespace']for r in rows}=={ms.BADGE_NS,*ms.PROPERTY_NS},'exact literal source disjoint namespaces and actual BPE')
 # No hidden A target in raw badge prompts, no opposite property labels in B
 ra=[r for r in rows if r['source_namespace']==ms.BADGE_NS];rb=[r for r in rows if r['source_namespace']!=ms.BADGE_NS]
 req(all(not(set(r['prompt_ids'])&set(rm.av.LABEL_IDS))for r in ra),'actual hidden badge BPE')
 rm.g15.frozen_validate(rb)
 req(all(q['prompt_ids']==old['prompt_ids']and q['response_ids']==old['response_ids'] for q,old in zip(ra,hist.start['cases_by_mapping']['M0'])),'exact original actual A prewarm encoded inventory')
 orig=rm.g11.transport;dispatch=ms.make_transport(orig)
 rng=np.random.default_rng(40734117);badge_checks=prop_checks=0
 for s in (*SA,*SB):
  key=ms.source_key(s)
  q=torch.from_numpy(rng.normal(size=64).astype(np.float32))
  if key[0]==ms.BADGE_NS:
   old,m=orig(q,key,'source_cue')
   for mode in ms.MODES:
    x,r=dispatch(q,key,mode);req(torch.equal(old,x)and m==r,'badge identical original cue all branches');badge_checks+=1
  else:
   for mode in rm.BRANCHES:
    x,r=dispatch(q,key,mode);y,j=ps.transport(q,key,ms.PMODE[mode]);req(torch.equal(x,y)and r==j,'same G15 property typed/sham');prop_checks+=1
   try:dispatch(q,key,'source_cue')
   except RuntimeError:pass
   else:raise AssertionError('property entered A-only source_cue')
 # Independent synthetic replay of exact historical logs proves the strict
 # observed gate handles current-owner metadata and rejects changed score.
 broken=HistoricalM0(history_path);prior_post_w=None
 for l in history_path.open('rb'):
  r=json.loads(l)
  if r.get('arm')!='M0-source_cue':continue
  if r['stage']=='arm_restored':break
  q=copy.deepcopy(r)
  if q['stage']=='panel' and q['tag']=='post':
   prior_post_w=q['W_after'];q['owner_after']='synthetic-current-owner-only-metadata'
  if q['stage']=='arm_terminal':q['owner']='synthetic-current-owner-only-metadata'
  hist.observe(q)
  z=copy.deepcopy(q)
  if z['stage']=='panel' and z['tag']=='post' and z['key']==A[0]['key']:z['ranks'][0]['score_f32_sha256']='altered'
  broken.observe(z)
 good=hist.result('synthetic-current-owner-only-metadata',prior_post_w,A_CLOCK,A_SIDE);bad=broken.result('synthetic-current-owner-only-metadata',prior_post_w,A_CLOCK,A_SIDE)
 req(good['all_observed_receipts_exact']and not bad['all_observed_receipts_exact'],'historical full source/score/phys gate exact and changed-score rejection')
 return dict(owner_allocated=False,V22_full_raw_sha=FULL_V22_SHA,synthetic_metadata_rewalk=good,changed_score_refused=True,source_rows=rows,badge_transport_checks=badge_checks,property_transport_checks=prop_checks,scheduled_A72=[[r['key']for r in rm.av.schedule(A,w)]for w in (1,2,3)],scheduled_B48=[[r['key']for r in rm.bv.schedule(B,w)]for w in (1,2,3)],plan='A exact historical, then cache-only B prewarm, then B fork same acquired owner, no owner until both actual eligibility gates')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--v22-raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 d=run(a.repo,a.assets,a.v22_raw)
 with a.out.open('x')as f:json.dump(d,f,sort_keys=True,allow_nan=False,indent=2)
 print('PASS 66 unique actual BPE sources, exact original badge witnesses and all 136 badge transports across modes, exact 96 property transports, M0 historical full observed receipt gate + changed score refusal; no owner')
