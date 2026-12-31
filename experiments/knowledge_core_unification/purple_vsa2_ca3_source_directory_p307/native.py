import argparse,json,random,os,tempfile
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
# Source-only authored contrast; labels are not injected into the organism.
VALUES=(('moisture','dry','wet'),('heat','hot','cold'),('level','low','high'),('color','red','tan'),('fluid','gas','oil'),('size','big','tiny'),('shape','arc','box'),('state','on','off'),('direction','up','down'),('answer','yes','no'),('name','Ada','Eve'),('name','Bo','Li'),('code','A7','B9'),('code','X','Y'),('stone','opal','jade'),('stone','obsidian','quartz'),('rare','xylophonic','zygomatic'),('light','dim','lit'),('sign','plus','minus'),('motion','run','sit'))
TEMPLATES=("The recorded {} is {}. Identify the assigned property.","Sample report: {} equals {}. State the observed value.")
MANUAL=(('order','Ada admires Eve. Identify the relation.','Eve admires Ada. Identify the relation.'),('order','Alice follows Bob and Carol. State the roles.','Carol follows Bob and Alice. State the roles.'),('negation','The lamp is bright. Report the status.','The lamp is not bright. Report the status.'),('negation','The panel contains gold. Identify the material.','The panel contains no gold. Identify the material.'),('direction','Move east then north. State the order.','Move north then east. State the order.'),('scope','Not all lamps are bright. Identify the condition.','All lamps are not bright. Identify the condition.'),('negation','There is a red mark. Identify the mark.','There is no red mark. Identify the mark.'),('order','Quartz is before jade. Give the sequence.','Jade is before quartz. Give the sequence.'))
HELD=(('order','Bo greets Li. Identify the relation.','Li greets Bo. Identify the relation.'),('order','Ada sees Eve then Bo. Report the order.','Bo sees Eve then Ada. Report the order.'),('negation','The mark is present.','The mark is not present.'),('negation','This unit has no fault.','This unit has a fault.'),('code','Token A7 precedes B9.','Token B9 precedes A7.'),('scope','No dogs chase cats.','Dogs chase no cats.'),('order','A before B. Give the sequence.','B before A. Give the sequence.'),('code','Tag X identifies the record.','Tag Y identifies the record.'),('ru','Лев видит кота.','Кот видит льва.'),('zh','猫追狗。','狗追猫。'),('short','Sequence A B C.','Sequence C B A.'),('answer','The answer is yes.','The answer is no.'),('order','Ada met Bo then Eve.','Eve met Bo then Ada.'),('direction','Left then right.','Right then left.'),('path','Ada Eve Ada Bo Ada.','Ada Bo Ada Eve Ada.'),('order','Alice saw Bob near Carol.','Carol saw Bob near Alice.'))
PARAPHRASES=(("equiv","Ada greets Eve.","Ada says hello to Eve."),("equiv","The mark is present.","There is a mark."),("equiv","It is cold and wet.","The material is wet and cold."),("equiv","Bo arrives before Li.","Li arrives after Bo."),("equiv","The lamp is not bright.","The lamp is dim."),("equiv","Move left then right.","Go left, then go right."),("equiv","The answer is yes.","Yes is the answer."),("equiv","The red object belongs to Ada.","Ada owns the red object."))
def vector(x):return x.detach().float().cpu().contiguous().numpy().reshape(-1).copy()
def hashv(x):return sha256(x.astype('<f4').tobytes()).hexdigest()
def cosine(a,b):return float((a@b)/(np.linalg.norm(a)*np.linalg.norm(b)))
from .directory import Directory,Registration,row_pin,digest
from ..purple_vsa2_source_span_plan_p266.plan import make_plan
from ziwago.app import tokenizer
def run(core,torch,checkpoint,arm):
 from ziwago.cognition.language.parts.banks import ReadoutBanks
 obj=torch.load(checkpoint,map_location='cpu',weights_only=False);base=obj['state'];pin=obj['pin'];tr=obj['torch'];nr=obj['numpy'];rr=obj['random'];del obj
 def restore():
  core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
 def read(source):
  clock=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));ids=core.encode_text(source);content=core.clause_content_ids(ids) or ids
  with core.evaluation_context():
   poles=core.compute_clause_attractor_poles(source);q=core._decoder_query(poles[0],poles).detach().float().clone();indices=list(map(int,core.last_selected_ca3_pole_indices));res=[float(x) for x in core.last_selected_ca3_pole_resonances]
  assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==clock
  return torch.nn.functional.normalize(q,dim=0),content,indices,res
 def owner_pins(r):
  return {key:hashv(vector(getattr(r,key)))for key in ('w_ca3_attractors','w_ca3_sdr','w_ca3_salience','w_episode_trace','w_episode_trace_len')}
 pairs=list(HELD)+list(PARAPHRASES);rows=[];restore();encoder=data_sha256((core.vsa_encoder.w_proj,core.vsa_encoder.base_active_bins,core.vsa_encoder.hashed_sdr.micro_weights));tokpin=sha256(json.dumps(ASSETS,sort_keys=True,separators=(',',':')).encode()).hexdigest();vocab,merges,cache=tokenizer._worker_bpe_state();split=tokenizer._GPT2_PAT.findall;enc=lambda x:tokenizer._bpe_encode_piece(x,vocab,merges,cache)
 def proof(t):return make_plan(t,tokpin,split,enc,core.encode_text(t),core.CONTENT_STOP)
 for kind,a,b in pairs:
  restore();qa,ia,na,ra=read(a);restore();qb,ib,nb,rb=read(b);restore();r=core.dendritic_plateau_readout;before=owner_pins(r);n0=int(r.w_ca3_attractors.shape[0]);clock=int(core.chemistry.tick)
  # Same real CA3 address registrar as the vectorized learning batch, only
  # observed source IDs and no response content, no fact, no token trace/write.
  with torch.no_grad():
   ar=ReadoutBanks._imprint_ca3_pole(r,qa,ia,[],1.0);br=ReadoutBanks._imprint_ca3_pole(r,qb,ib,[],1.0)
  assert int(core.chemistry.tick)==clock;after=owner_pins(r);assert before['w_episode_trace']==after['w_episode_trace'] and before['w_episode_trace_len']==after['w_episode_trace_len']
  n1=int(r.w_ca3_attractors.shape[0]);ns=digest([pin,len(rows),a,b,'actual-native-fork']);d=Directory();pro=[proof(a),proof(b)]
  for i,q,row in zip(pro,(qa,qb),(ar,br)):
   reg=Registration(i.input_digest,i.digest,encoder,ns,int(row),row_pin(vector(r.w_ca3_attractors[row])),hashv(vector(q)));d=d.register(reg,expected=d.sha,actual_row=vector(r.w_ca3_attractors[row]),namespace=ns)
  aq,_,an,ares=read(a);bq,_,bn,bres=read(b);arp,ars=r.resolve_episode_pole(aq);brp,brs=r.resolve_episode_pole(bq)
  actual=np.stack([vector(x)for x in r.w_ca3_attractors]);resolved=[]
  for text in (a,b):
   live=proof(text);res=d.resolve(source_sha=live.input_digest,source_plan=live.digest,encoder_sha=encoder,namespace=ns,expected=d.sha,actual_rows=actual);assert not res['fact_authority'];resolved.append(res)
  neg=proof(a+'?');unobserved=d.resolve(source_sha=neg.input_digest,source_plan=neg.digest,encoder_sha=encoder,namespace=ns,expected=d.sha,actual_rows=actual);assert unobserved['row'] is None
  assert all(x['row'] is None for x in resolved) if ar==br else [x['row']for x in resolved]==[ar,br]
  rows.append(dict(directory=d.sha,source_directory=resolved,unknown_status=unobserved['status'],kind=kind,a=a,b=b,pre_cos=cosine(vector(qa),vector(qb)),pre_hashes=[hashv(vector(qa)),hashv(vector(qb))],registered=[int(ar),int(br)],post_selected=[an,bn],post_resonance=[ares,bres],post_hashes=[hashv(vector(aq)),hashv(vector(bq))],post_cos=cosine(vector(aq),vector(bq)),resolved=[arp,brp],resolve_scores=[float(ars),float(brs)],old_rows=n0,new_rows=n1,source_only=True,prior_pins=before,after_pins=after))
  print(arm,kind,ar,br,arp,brp,flush=True)
 restore()
 def summary(rs):
  return dict(n=len(rs),registration_distinct=sum(x['registered'][0]!=x['registered'][1] for x in rs),resolved_distinct=sum(x['resolved'][0]!=x['resolved'][1] and None not in x['resolved']for x in rs),resolved_exact=sum(x['resolved']==x['registered']for x in rs),both_own=sum(min(x['registered'])>=x['old_rows']for x in rs),post_hash_distinct=sum(x['post_hashes'][0]!=x['post_hashes'][1]for x in rs))
 return dict(pin=pin,arm=arm,physical_ticks=0,contrast=summary(rows[:16]),equivalent=summary(rows[16:]),directory_contrast_recovered=sum(all(x['row'] is not None for x in r['source_directory'])for r in rows[:16]),directory_contrast_refused_shared=sum(all(x['status']=='shared_row_unresolved'for x in r['source_directory'])for r in rows[:16]),unknown_refused=len(rows),rows=rows)
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--package-root',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--arm',choices=('base','ordered'),required=True);a=p.parse_args()
 assert Path(ziwago.__file__).resolve().parents[1]==a.package_root.resolve();runtime=runtime_package_sha256(a.package_root);assert runtime==({'base':'9b7c355e6dd7eecf17926c0991f0cb772e1e8e9815698c9daed3cf1aea39d280','ordered':'7cdb0260eebcebd61fafa68588a1e7b7898ec836b7f441293a0bacd603bd4c71'}[a.arm],233)
 for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
 seed=11867;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,a.checkpoint,a.arm);a.out.write_text(json.dumps(dict(scope='P307_ca3_source_directory',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()
