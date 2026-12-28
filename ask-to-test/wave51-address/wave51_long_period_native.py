"""Wave51 fixed longer-period lexical binder control on public BPE, actual native preparation.
Controlled synthetic requests demonstrate a structural alias, not semantic accuracy.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
import ziwago.cognition.language.role_address as role_module
from ziwago.cognition.language.role_address import MAX_REQUEST_TOKENS
from long_period_control import bind_request_long_period as bind_request
role_module.bind_request=bind_request
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,default=71);a=p.parse_args()
torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(row):print(json.dumps(row,ensure_ascii=False,allow_nan=False),flush=True)
def digest(c):return data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}))
def sha(x):return data_sha256(x.detach().cpu().contiguous())
c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
labels=[c.encode_text(w)[0]for w in ('red','blue','green','yellow')]+[c.eos_token_id];c.spiking_language_loop.ensure_tokens(labels)
scene='The red cup is beside the blue plate.'
examples=[]
for distance in (63,64,65):
 words=['red']+['then']*(distance-1)+['blue'];other=words.copy();other[0],other[-1]=other[-1],other[0]
 req1=' '.join(words);req2=' '.join(other);ids1=c.encode_text(req1);ids2=c.encode_text(req2);assert len(ids1)==len(ids2)==distance+1<=MAX_REQUEST_TOKENS
 assert ids1[0]!=ids1[-1] and [ids1[-1],*ids1[1:-1],ids1[0]]==ids2 and sorted(ids1)==sorted(ids2)
 v1=torch.tensor(bind_request([c.get_vec64(t).tolist()for t in ids1]));v2=torch.tensor(bind_request([c.get_vec64(t).tolist()for t in ids2]));examples.append((distance,req1,req2,ids1,ids2,v1,v2))
for d,r1,r2,_,_,_,_ in examples:
 for s in (f'{scene}\n{r1}',f'{scene}\n{r2}'):c.encode_text(s)
anchor=digest(c);emit({'stage':'start','source_commit':'01d384e2e186c125274031b0a93ace82113ae7d0','runtime_source_sha':runtime_source_sha256(),'seed':a.seed,'actual_shape':[4,256],'word_ids':labels,'scope':'Fixed disjoint-cycle permutation replacing only binding in process; no semantic or learning claim.','period':37145})
for distance,r1,r2,i1,i2,v1,v2 in examples:
 emit({'stage':'bipolar_address','distance':distance,'request_a':r1,'request_b':r2,'ids_a':i1,'ids_b':i2,'code_sha_a':sha(v1),'code_sha_b':sha(v2),'code_equal':torch.equal(v1,v2),'cosine':float(torch.nn.functional.cosine_similarity(v1,v2,dim=0)), 'shape':list(v1.shape)})
 for mode in ('role_address',):
  rows=[]
  for req in (r1,r2):
   prompt=f'{scene}\n{req}';start=c.chemistry.tick
   with ExternalEvaluationBackupCache() as cache,c.evaluation_context(external_backup_cache=cache):
    qr=c.compute_stimulus_vec64(c.encode_text(prompt));q,poles,out=c._prepare_language_query(prompt,qr,query_preparation_mode=mode,hippocampal_learning_override=False)
    selected=c._decoder_query(q,poles).detach().cpu().clone();frames=[{'tick':f.tick_id,'raster_sha':sha(f.spikes_by_zone),'mesh_sha':sha(f.mesh_final_source),'active':list(f.active_zone_ids)}for f in out.zone_event_frames];physical_ticks=int(c.chemistry.tick)-start
    rows.append({'selected_sha':sha(selected),'selected':selected.tolist(),'native_initial_q_sha':sha(qr),'physical_ticks':physical_ticks,'first_out_frames':frames,'concepts':c._language_concept_labels(c.encode_text(prompt))})
   assert digest(c)==anchor
  qa,qb=[torch.tensor(r['selected'])for r in rows];emit({'stage':'native_prep','mode':mode,'distance':distance,'selected_equal':torch.equal(qa,qb),'selected_cosine':float(torch.nn.functional.cosine_similarity(qa,qb,dim=0)),'first_frames_equal':rows[0]['first_out_frames']==rows[1]['first_out_frames'],'rows':rows,'exact_full_rollback':True})
assert any(d==64 for d,_,_,_,_,v1,v2 in examples)
c.close();emit({'stage':'summary','status':'completed'})
