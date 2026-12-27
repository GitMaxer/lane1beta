"""Run from candidate repo root with exact baseline gates.py path as argv[1].
Outputs synthetic full raw native receipts (wall latency separately), no user data.
"""
import os,sys,ast,textwrap,random,json,copy
sys.path.insert(0,os.getcwd());sys.path.insert(0,os.path.join(os.getcwd(),'tests'))
import torch,numpy as np,pytest
from test_trace_first_trainer import tiny
from test_nightlab_07_generation_receipts import configure
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.evaluation import gates
from ziwago.app import tokenizer
from unittest.mock import patch
torch.set_num_threads(1)
src=open(sys.argv[1]).read()
node=next(n for n in ast.walk(ast.parse(src)) if isinstance(n,ast.FunctionDef) and n.name=='_measure_retention')
scope=dict(vars(gates));exec(textwrap.dedent(ast.get_source_segment(src,node)),scope);base_fn=scope['_measure_retention']
def sha(c):return data_sha256(c.export_runtime_state())
def seed(): random.seed(1);np.random.seed(1);torch.manual_seed(1)
out=[]
for case,eventful,bpe in [('eventful',True,False),('silent',False,False),('native_bpe_silent',False,True)]:
 seed()
 with pytest.MonkeyPatch.context() as mp:
  c=configure(tiny.__wrapped__(mp),eventful)
  if bpe:
   vocab={char:32+byte for byte,char in tokenizer._GPT2_BYTE_ENCODER.items()}
   mp.setattr(tokenizer,'_WORKER_VOCAB',vocab)
   mp.setattr(tokenizer,'_WORKER_MERGES',{})
   mp.setattr(tokenizer,'_WORKER_CACHE',{})
   del c.encode_text
   c._id_to_token_raw.update({tid:char for char,tid in vocab.items()})
  anchor=sha(c)
  def run(fn):
   old=c.pure_neural_generate_response;rows=[]
   nonce=iter(['a1b2c3d4','e5f6a7b8','9012abcd'])
   def observed(prompt,*args,**kwargs):
    start=sha(c);tick=int(c.chemistry.tick);cache_before=copy.deepcopy(tokenizer._WORKER_CACHE)
    r=old(prompt,*args,**kwargs)
    report=copy.deepcopy(r);wall=report.pop('latency_ms',None)
    rows.append(dict(start=start,end=sha(c),start_tick=tick,end_tick=int(c.chemistry.tick),
                     cache_before=cache_before,cache_after=copy.deepcopy(tokenizer._WORKER_CACHE),
                     report=report,wall_ms=wall))
    return r
   with patch.object(c,'pure_neural_generate_response',observed),patch.object(gates.secrets,'token_hex',lambda _n:next(nonce)):
    score,detail=fn(c,1.)
   assert sha(c)==anchor
   assert len(rows)==4 and detail['available']
   return dict(score=score,detail=detail,rows=rows,end_anchor=sha(c))
  b=run(base_fn);a=run(gates._measure_retention)
  def plain(row):return {k:v for k,v in row.items() if k!='wall_ms'}
  out.append(dict(case=case,anchor=anchor,baseline=b,candidate=a,
      source_exact=plain(b['rows'][0])==plain(a['rows'][0]),
      initial_recall_exact=plain(b['rows'][1])==plain(a['rows'][1]),
      source_output_exact=b['rows'][0]['report']==a['rows'][0]['report'],
      initial_recall_output_exact=b['rows'][1]['report']==a['rows'][1]['report'],
      candidate_filler_starts_at_source=a['rows'][2]['start']==a['rows'][0]['end'],
      baseline_filler_starts_at_source=b['rows'][2]['start']==b['rows'][0]['end'],
      score_and_detail_equal=b['score']==a['score'] and b['detail']==a['detail']))
print(json.dumps(out,sort_keys=True,indent=2))
