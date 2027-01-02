"""Actual native cue analog vs temporal transport; matched physical motor queries with codec placement."""
import argparse,collections,copy,json
from pathlib import Path
import torch
from role_credit import setup
from source_lane import canonical_transmission,encode_frame,unit
from frame import canonical
from layout import raw
from lane_run import panel
from probe import clock,sha,PIN
from ziwago.organism.trainer_handoff import runtime_source_sha256

def canonical_weights(c,ids):
 stop={'the','a','an','to','of','in','on','is','are','was','were','and','or','for','with','that','this','it','do','can','you','what','how','why','where','when','who','tell','me','about'};strip=" .,!?;:'()[]{}"+chr(34)
 z=[];acc=None;total=0.
 for pos,t in enumerate(ids):
  v=c.get_vec64(t);decoded=c.decode_token(t);wstr=decoded.strip(strip).lower();w=3.5*(1.+.15*(pos/float(max(1,len(ids))))) if len(wstr)>=4 and wstr not in stop else .25
  if acc is None:acc=torch.zeros_like(v)
  acc=acc+w*v;total+=w;b=raw(c._id_to_token_raw,[t]);partial=False
  try:b.decode('utf-8','strict')
  except UnicodeDecodeError:partial=True
  z.append(dict(pos=pos,id=t,bytes_hex=b.hex(),decoded=decoded,normalized=wstr,weight=w,partial_utf8=partial))
 return z,torch.nn.functional.normalize(acc/max(1e-5,total),p=2,dim=-1)

def geometry(c,data):
 out=[];frames=sorted({tuple(r['declared_frame']) for r in data})
 for frame in frames:
  ids,pre,post=canonical_transmission(c,frame);report=copy.deepcopy(c.last_temporal_report);weights,replica=canonical_weights(c,ids);assert torch.equal(pre,replica)
  factor=encode_frame(c,frame,'factor');factor_post=unit(c._transmit_temporal_vector(factor));freport=copy.deepcopy(c.last_temporal_report)
  out.append(dict(frame=frame,canonical=canonical(frame),tokens=weights,canonical_pre=pre.tolist(),canonical_post=post.tolist(),canonical_pre_sha=sha(pre),canonical_post_sha=sha(post),canonical_codec_report=report,factor_pre=factor.tolist(),factor_post=factor_post.tolist(),factor_pre_sha=sha(factor),factor_post_sha=sha(factor_post),factor_codec_report=freport))
 return out

def evaluate(a):
 seed=a.seed;o,c,base,arc,hf,owners,data,positions,writer_ticks=setup(a,seed);h=c.life.hippo.episodic;l=c.spiking_language_loop;w0=sha(l.w_projector);s0=int(l.total_updates);t0=clock(c)
 # This measurement is actual native codec, but no integrated physical tick is advanced; rollback all telemetry.
 with c.evaluation_context():g=geometry(c,data)
 assert clock(c)==t0 and sha(l.w_projector)==w0 and int(l.total_updates)==s0
 queries=panel(o,c,hf,owners,data,positions,base,seed,['off','canonical_pre','factor_post'],'before_codec');assert clock(c)==t0 and sha(l.w_projector)==w0 and int(l.total_updates)==s0
 return dict(seed=seed,mode='codec_placement',base=base,owners=data,before=queries,after=[],controls=[],training=None,geometry_audit=g,training_ticks=clock(c),physical_ticks=base['physical_ticks']+writer_ticks+sum(q['ticks'] for q in queries),sll=int(l.total_updates),verified_owners=len(owners),public_calls=base['public_calls']+len(queries),teacher_calls=base['teacher_calls'],writer_ticks=writer_ticks,role_training_ticks=0)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--role-prior',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);r=evaluate(a);(a.dir/f'codec_{a.seed}.json').write_text(json.dumps(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),result=r),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
