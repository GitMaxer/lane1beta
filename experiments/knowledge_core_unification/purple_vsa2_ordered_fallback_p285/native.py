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
def vector(x):return x.detach().float().cpu().contiguous().numpy().reshape(-1).copy()
def hashv(x):return sha256(x.astype('<f4').tobytes()).hexdigest()
def cosine(a,b):return float((a@b)/(np.linalg.norm(a)*np.linalg.norm(b)))
def run(core,torch,checkpoint,journal_path=None,runtime=None,subset="all"):
 obj=torch.load(checkpoint,map_location='cpu',weights_only=False);base=obj['state'];pin=obj['pin'];tr=obj['torch'];nr=obj['numpy'];rr=obj['random'];del obj
 def restore():
  core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
 def read(source):
  restore();clock=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));ids=core.encode_text(source);raw=vector(core.compute_stimulus_vec64(ids));restore()
  with core.evaluation_context():
   poles=core.compute_clause_attractor_poles(source);q=vector(core._decoder_query(poles[0],poles));content=core.clause_content_ids(ids);indices=list(map(int,core.last_selected_ca3_pole_indices));res=[float(x) for x in core.last_selected_ca3_pole_resonances]
  assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==clock;restore()
  return raw,q,dict(raw=hashv(raw),query=hashv(q),content=[int(x) for x in content],indices=indices,res=res,token_ids=[int(x) for x in ids])
 pairs=[(name,t.format(name,a),t.format(name,b)) for name,a,b in VALUES for t in TEMPLATES]+list(MANUAL);rows=[]
 assert len(pairs)==48
 pairs=(pairs+list(HELD)) if subset=="all" else list(HELD)
 def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
 identity=sha256(canonical([pin,runtime,pairs,sha256(Path(__file__).read_bytes()).hexdigest()])).hexdigest()
 if journal_path is not None and journal_path.exists():
  envelope=json.loads(journal_path.read_text());body=envelope['body'];assert sha256(canonical(body)).hexdigest()==envelope['sha256'] and body['identity']==identity
  rows=body['rows'];assert len(rows)<=len(pairs) and all((r['kind'],r['source_a'],r['source_b'])==p for r,p in zip(rows,pairs));print('verified resumed pairs',len(rows),flush=True)
 def save():
  if journal_path is None:return
  body=dict(identity=identity,rows=rows);envelope=dict(body=body,sha256=sha256(canonical(body)).hexdigest());fd,name=tempfile.mkstemp(prefix=journal_path.name+'.',dir=journal_path.parent)
  try:
   with os.fdopen(fd,'wb') as out:out.write(canonical(envelope));out.flush();os.fsync(out.fileno())
   os.replace(name,journal_path)
  finally:
   if os.path.exists(name):os.unlink(name)
 for kind,a,b in pairs[len(rows):]:
  ra,qa,ma=read(a);rb,qb,mb=read(b);rows.append(dict(kind=kind,source_a=a,source_b=b,a=ma,b=mb,raw_distinct=ma['raw']!=mb['raw'],query_distinct=ma['query']!=mb['query'],raw_cosine=cosine(ra,rb),query_cosine=cosine(qa,qb)));save();print(kind,ma['raw']!=mb['raw'],ma['query']!=mb['query'],flush=True)
 return dict(pin=pin,rows=rows,physical_ticks=0)
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--package-root',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--subset',choices=('all','held'),required=True);a=p.parse_args()
 assert Path(ziwago.__file__).resolve().parents[1]==a.package_root.resolve();runtime=runtime_package_sha256(a.package_root);assert runtime in [('9b7c355e6dd7eecf17926c0991f0cb772e1e8e9815698c9daed3cf1aea39d280',233),('3eae85c2e6e6dcc563b9d054bbbe6f790e4e0176bb518d106248268023c0d933',233),('7cdb0260eebcebd61fafa68588a1e7b7898ec836b7f441293a0bacd603bd4c71',233)]
 for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
 seed=11867;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,a.checkpoint,a.out.with_suffix(".journal.json"),runtime,a.subset);a.out.write_text(json.dumps(dict(scope='P285_ordered_source_contrasts',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()
