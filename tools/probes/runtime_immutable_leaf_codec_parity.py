"""Same-process native paired benchmark, reference function bodies from exact main.
No alternate model, no response repairs, no physical policy changes.
"""
import argparse,ast,cProfile,hashlib,json,pstats,random,sys,time
from contextlib import contextmanager
from pathlib import Path
from nightlab_native_fixtures import owner
from ziwago.cortex import moe_cortex as mc
from ziwago.organism.trainer_handoff import data_sha256

NAMES=('export_runtime_tree','_iter_runtime_tensors','_prepare_overlap_safe_sources',
       'validate_runtime_tree_data','load_runtime_tree','load_runtime_paths')

def make_reference(path):
 raw=path.read_bytes()
 digest=hashlib.sha256(raw).hexdigest()
 if digest!='a9cd763f37ffac5358b02b9500a2e0274910d9a7a5b98aa84eabd3a0dbad17b8':
  raise ValueError('baseline must be exact 5abf6fb pinned moe_cortex.py')
 tree=ast.parse(raw.decode())
 nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in NAMES]
 assert {n.name for n in nodes}==set(NAMES)
 namespace=dict(vars(mc))
 exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
 return {name:namespace[name] for name in NAMES},digest

@contextmanager
def reference_scope(reference):
 original={name:getattr(mc,name) for name in NAMES}; patched=[]
 # Preserve every call site: functions imported by flat/readout/language,
 # module function refs, recursive old function globals, lazy imports.
 for module in list(sys.modules.values()):
  if module is None or not getattr(module,'__name__','').startswith(('ziwago','train_ziwago_')):continue
  attrs=vars(module)
  for name,function in original.items():
   if attrs.get(name) is function:
    patched.append((module,name,function));setattr(module,name,reference[name])
 try:yield
 finally:
  for module,name,function in reversed(patched):setattr(module,name,function)

@contextmanager
def candidate_scope():yield

def run(c,before,reference,mode,profile=None):
 with (reference_scope(reference) if mode=='base' else candidate_scope()):
  if profile:profile.enable()
  start=time.perf_counter_ns()
  with c.evaluation_context():
   entered=time.perf_counter_ns()
   result=c.pure_neural_generate_response('alpha gives beta query agent',max_tokens=2)
   decoded=time.perf_counter_ns()
  final=time.perf_counter_ns()
  if profile:profile.disable()
  # Hashing is outside timing. Byte-identical rollback under each codec path.
  assert data_sha256(c.export_runtime_state())==before
 result.pop('latency_ms',None)
 return {'enter_ms':(entered-start)/1e6,'decode_ms':(decoded-entered)/1e6,
         'exit_ms':(final-decoded)/1e6,'total_ms':(final-start)/1e6,
         'result_sha256':data_sha256(result),'anchor_sha256':before}

def raw_state_parity(c,before,reference,mode):
 # Separate untimed witness. Do not mix full-state hashing with performance
 # timings or project away process-local pointer fields within one owner.
 with (reference_scope(reference) if mode=='base' else candidate_scope()):
  with c.evaluation_context():
   result=c.pure_neural_generate_response('alpha gives beta query agent',max_tokens=2)
   result.pop('latency_ms',None)
   witness=(data_sha256(result),data_sha256(c.export_runtime_state()))
  assert data_sha256(c.export_runtime_state())==before
 return witness


def main():
 p=argparse.ArgumentParser();p.add_argument('baseline_file',type=Path);p.add_argument('--pairs',type=int,default=8);a=p.parse_args()
 if a.pairs<1:raise ValueError('pairs must be positive')
 ref,digest=make_reference(a.baseline_file);rng=random.Random(137);rows=[];profiles={};raw_state=[]
 for seed in (17,29,53):
  c=owner(seed);before=data_sha256(c.export_runtime_state())
  try:
   witnesses={mode:raw_state_parity(c,before,ref,mode) for mode in ('base','candidate')}
   assert witnesses['base']==witnesses['candidate']
   raw_state.append({'seed':seed,**witnesses})
   for mode in ('base','candidate'):run(c,before,ref,mode)
   for i in range(a.pairs):
    order=['base','candidate'];rng.shuffle(order);pair={}
    for mode in order:pair[mode]=run(c,before,ref,mode)
    assert pair['base']['result_sha256']==pair['candidate']['result_sha256']
    rows.append({'seed':seed,'pair':i,'order':order,**pair})
   if seed==29:
    for mode in ('base','candidate'):
     prof=cProfile.Profile()
     for _ in range(3):run(c,before,ref,mode,profile=prof)
     counts={}
     for (f,l,name),(cc,nc,tt,ct,_) in pstats.Stats(prof).stats.items():
      if name in (*NAMES,'_runtime_tensor_bytes_equal'):
       if name=='load_runtime_tree' and 'moe_cortex.py' not in f:continue
       counts[name]={'calls':nc,'primitive_calls':cc,'self_s':tt,'cumulative_s':ct}
     profiles[mode]=counts
  finally:c.close()
 print(json.dumps({'baseline_sha256':digest,'rows':rows,'functions':profiles,'raw_in_eval_state':raw_state}))
if __name__=='__main__':main()
