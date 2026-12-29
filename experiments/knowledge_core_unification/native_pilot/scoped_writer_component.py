#!/usr/bin/env python3
"""Actual native readout component entry point; no full organism owner or learning claim."""
import argparse,types,json
from pathlib import Path
import torch
import role_source_panel as rp
from scoped_writer import ScopedWriter
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.app.tokenizer import _init_bpe_worker,_worker_bpe_state,_GPT2_PAT,_bpe_encode_piece,_GPT2_BYTE_DECODER
class Component:pass
def run(assets):
 a=assets/"data"/"gpt2";_init_bpe_worker(str(a/"vocab.json"),str(a/"merges.txt"));v,m,c=_worker_bpe_state()
 core=Component();core.dendritic_plateau_readout=DendriticPlateauMatrixReadout(d_dend=128,max_pos=8,seed=2939);core._id_to_token_raw={v:k for k,v in v.items()}
 events=rp.panel();e={x.source_id:x for x in events};keys=("train-0-0-giver-0","train-0-0-receiver-0","train-0-0-giver-1")
 controller=ScopedWriter(core,events);out=[];q=torch.nn.functional.normalize(torch.arange(1,65,dtype=torch.float32),dim=0);truth=rp.teacher_inventory();ro=core.dendritic_plateau_readout
 try:
  with controller.batch_scope(core,keys,out.append):
   for key in keys:
    p=e[key];ids=[i for piece in _GPT2_PAT.findall(" "+p.prompt)for i in _bpe_encode_piece(piece,v,m,c)]
    controller.begin_source(core,p.prompt,ids,_GPT2_BYTE_DECODER,train=True)
   for key in keys:
    p=e[key];ids=[i for piece in _GPT2_PAT.findall(" "+p.prompt)for i in _bpe_encode_piece(piece,v,m,c)]
    tid=rp.NAME_IDS[rp.NAMES.index(truth[key])]
    idx=ReadoutBanks._imprint_ca3_pole(ro,q,ids,[tid],1.)
    ro.register_episode_trace(idx,[tid,50256])
  assert [x["row"]for x in out if x["stage"]=="scoped_ca3_write"]==[0,1,0]
  assert [x["admission"]for x in out if x["stage"]=="scoped_ca3_write"]==["APPEND","APPEND","MERGE"]
  assert [ro.episode_trace_status(i)for i in range(2)]==["unique","unique"]
  assert torch.equal(ro.w_ca3_attractors[0],ro.w_ca3_attractors[1])
  print(json.dumps(dict(status="ACTUAL_NATIVE_COMPONENT_PASS",controlled_identical_q=True,actual=out,full_owner=False,acquisition_claim=False),ensure_ascii=False,sort_keys=True))
 finally:controller.close()
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);run(a.assets)
