"""Read-only actual native source short-token preservation; no target IDs."""
import argparse,contextlib,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import run_native as rn
import crossed_panel as cross
from typed_filter import FilterScope
SEED=3527;ARMS=('stock','preserve','sham');EOS=50256

def require(v,m):
 if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def inventory():
 # Predeclared distinct literal V4 sources; hold task label absent. Replace
 # one exact observed ref OR mass span, leaving all other source bytes intact.
 base=list(cross.inventory('B'));rows=[];seen=set();groups=sorted({s.group for s in base});by={g:[s for s in base if s.group==g]for g in groups};require(len(groups)==6,'six disjoint literal ref groups')
 # Use one source per family so exact pairs are independent of prior archive.
 for kind,offset in [('ref',0),('mass',8)]:
  for i in range(8):
   s=by[groups[i%len(groups)]][offset+i//len(groups)]
   raw=s.raw;f=cross.parse(raw);require(f is not None,'source parser');entity=f.participants[i%2];sp=entity.identity if kind=='ref'else entity.measurement
   old=sp.text(raw);replacement=f'R{80+i:02d}'.encode()if kind=='ref'else str(12+i).encode();require(replacement!=old.encode(),'changed literal only')
   altered=raw[:sp.start]+replacement+raw[sp.end:];f2=cross.parse(altered);require(f2 is not None,'replacement maintains actual declared grammar')
   # Compare every source factor after reverting edited span, no target fields.
   require(altered[:sp.start]+raw[sp.start:sp.end]+altered[sp.start+len(replacement):]==raw,'one exact span changed')
   for side,b in [('base',raw),('altered',altered)]:
    require(b not in seen,'distinct raw paired sources');seen.add(b);rows.append(dict(key=f'{kind}-{i}-{side}',pair=f'{kind}-{i}',category=kind,side=side,raw=b.decode(),raw_sha=sha(b),changed_span=[sp.start,sp.end],old=old,replacement=replacement.decode(),source_family=s.source_id,ref_group=s.group))
 require(len(rows)==32,'fixed source only panel');return rows

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
 parent=Path(__file__).resolve().parent.parent;pins=json.loads(Path(__file__).with_name('SOURCE_PINS.json').read_text());require(all(sha((parent/k).read_bytes())==v for k,v in pins.items()),'frozen source/native seams')
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(a.repo.resolve(),a.assets.resolve());torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);start=time.monotonic()
 def guard():require(time.monotonic()-start<1800 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded disposable native read owner')
 core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids);rows=inventory();before_inventory_digest=nr.digest(core)
  for r in rows:r['prompt_ids']=core.encode_text(r['raw'])
  require(len({tuple(r['prompt_ids'])for r in rows})==32,'distinct actual BPE');pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick)
  with a.out.open('x')as file:
   def emit(r):file.write(json.dumps(r,separators=(',',':'),allow_nan=False,sort_keys=True)+'\n');file.flush()
   emit(dict(stage='start',seed=SEED,runtime=rn.ar.RUNTIME,arms=ARMS,cases=rows,owner=pin,W=w,tick=tick,pins=pins,teacher_targets=0,owner_before_BPE_preflight=before_inventory_digest,owner_after_BPE_preflight=pin))
   parity={}
   for arm in ('stock_bare',*ARMS):
    with nr.ExternalEvaluationBackupCache()as cache:
     for r in (rows[:2]if arm=='stock_bare'else rows):
      guard();before=int(core.chemistry.tick);ref=GenerationCase(r['key'],r['pair'],r['raw'],('diagnostic-only',));ge=[]
      with core.evaluation_context(external_backup_cache=cache):
       with (contextlib.nullcontext()if arm=='stock_bare'else FilterScope(core,r['raw'].encode(),cross.parse,arm,ge.append).scope()),rn.cap.observe_source(core,'stock')as events,observe(core,[],ids,1)as(ranks,receipts):
        gen=core.pure_neural_generate_response(r['raw'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
       end=int(core.chemistry.tick);check=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=before,end_tick=end,max_tokens=2,recovery=1,release=True);raw=score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-before,max_tokens=2,expected_vocab_count=50257);raw.update(check)
      after_owner=nr.digest(core);after_W=nr.data_sha256(core.spiking_language_loop.w_projector);after_tick=int(core.chemistry.tick)
      require(after_owner==pin and after_W==w and after_tick==tick,f'exact pristine owner/W/tick rollback: owner {pin} -> {after_owner}; W {w} -> {after_W}; tick {tick} -> {after_tick}')
      signature=sha(json.dumps(dict(actual=raw,ranks=ranks,receipts=receipts,events=events),sort_keys=True,separators=(',',':'),allow_nan=False).encode())
      if arm=='stock_bare':parity[r['key']]=signature
      if arm=='stock' and r['key']in parity:require(signature==parity[r['key']],'actual stock bare and wrapped byte-exact parity')
      emit(dict(stage='panel',arm=arm,key=r['key'],pair=r['pair'],category=r['category'],side=r['side'],actual=raw,ranks=ranks,receipts=receipts,events=events,geometry=ge,owner_after=pin,W_after=w,parity_sha=signature))
    emit(dict(stage='arm_terminal',arm=arm,owner=pin,W=w,tick=tick))
   emit(dict(stage='terminal',status='COMPLETE',owner=pin,W=w,train_ticks=0,wall=time.monotonic()-start,release_permitted=False))
 finally:core.close()
if __name__=='__main__':main()
