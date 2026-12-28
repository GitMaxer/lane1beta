"""Fresh receiver structural audit of own generated canonical checkpoint vs actual native restored runtime."""
import argparse,collections,json,tempfile,math
from pathlib import Path
import torch
from native_process_roundtrip import build,file_sha,components,emit,SOURCE
from ziwago.organism.trainer_handoff import data_sha256
def describe(x):
 if isinstance(x,torch.Tensor):return {'type':'tensor','dtype':str(x.dtype),'shape':list(x.shape),'sha':data_sha256(x)}
 if type(x)in (bool,int,float)or x is None:return x if not isinstance(x,float)or math.isfinite(x)else str(x)
 if type(x)is str:return {'type':'str','sha':data_sha256(x),'length':len(x)}
 return {'type':type(x).__name__,'sha':data_sha256(x)}
def compare(a,b):
 diffs=[];counts=collections.Counter()
 def record(path,reason,x=None,y=None):
  counts[reason]+=1
  if len(diffs)<200:diffs.append({'path':[str(z)for z in path],'reason':reason,'checkpoint':describe(x),'runtime':describe(y)})
 def walk(x,y,path):
  if type(x)!=type(y):record(path,'type',x,y);return
  if isinstance(x,torch.Tensor):
   if x.dtype!=y.dtype or tuple(x.shape)!=tuple(y.shape):record(path,'tensor_geometry',x,y)
   elif not torch.equal(x,y) and data_sha256(x)!=data_sha256(y):record(path,'tensor_value',x,y)
  elif type(x)is dict:
   for key in x.keys()-y.keys():record(path+(key,),'checkpoint_only',x[key],None)
   for key in y.keys()-x.keys():record(path+(key,),'runtime_only',None,y[key])
   for key in x.keys()&y.keys():walk(x[key],y[key],path+(key,))
  elif type(x)in (list,tuple):
   if len(x)!=len(y):record(path,'sequence_length',x,y)
   else:
    for i,(l,r)in enumerate(zip(x,y)):walk(l,r,path+(i,))
  elif data_sha256(x)!=data_sha256(y):record(path,'scalar_value',x,y)
 walk(a,b,());return {'counts':dict(counts),'differences':diffs}
def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--mode',choices=('ordinary','framed'),required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
 ref=json.loads((a.data/'manifest.json').read_text());dense=a.data/'native.pt';assert file_sha(dense)==ref['files']['ordinary']['sha256']
 payload=torch.load(dense,map_location='cpu',weights_only=True);s=payload['core_runtime_state'];del payload
 s['core'].pop('loaded_checkpoint_path',None)
 with tempfile.TemporaryDirectory(prefix='actual_checkpoint_diff_')as temp:
  c=build(a.assets,Path(temp),a.seed,True)
  try:
   path=a.data/('native.pt'if a.mode=='ordinary'else'frames.pt')
   c.load_self_contained_checkpoint(path,**({'allow_episode_frames':True,'trusted_sha256':ref['files'][a.mode]['sha256']}if a.mode=='framed'else{}))
   current=c.export_runtime_state();current['core'].pop('loaded_checkpoint_path',None)
   result=compare(s,current)
   emit({'stage':'difference','source_commit':SOURCE,'mode':a.mode,'receiver_seed':a.seed,'saved_runtime_sha':data_sha256(s),'creator_owner_sha':ref['owner']['runtime_sha'],'loaded_runtime_sha':data_sha256(current),'components':components(c),**result})
  finally:c.close()
if __name__=='__main__':main()
