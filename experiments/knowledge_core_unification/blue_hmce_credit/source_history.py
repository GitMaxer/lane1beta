"""Owner-bound chronological source-only causal read history. No targets/score inputs."""
import hashlib,math,threading,os
from collections import deque
import torch
from source_panel import Source,parse
from credit import sha
THETA=.125
def req(v,m):
 if not v:raise RuntimeError(m)
class History:
 def __init__(self,loop,sources,capacity=64):
  req(type(capacity)is int and 2<=capacity<=128,'bounded history')
  self.loop=loop;self.owner=(os.getpid(),threading.get_ident());self.sources={}
  for s in sources:
   req(type(s)is Source and s.split=='train'and s.source_id not in self.sources,'train-only source scope')
   f=parse(s.raw);req(f is not None,'exact literal source grammar')
   body=s.raw[:f.question.start];marker=f.query_marker.resolve(s.raw);self.sources[s.source_id]=(s.digest,hashlib.sha256(body+b'|'+(b'badge' if b'badge color' in f.question.resolve(s.raw)else b'identity')).hexdigest(),marker)
  self.capacity=capacity;self.rows=deque(maxlen=capacity);self.pending=None;self.last_tick=-1
  self.events=set();self.counts={'qualified':0,'unpaired':0,'degenerate':0,'committed':0}
 def check(self,loop):
  req(loop is self.loop and self.owner==(os.getpid(),threading.get_ident()),'exact native history owner')
 def propose(self,loop,lesson,role,ticks,x,arm):
  self.check(loop);req(self.pending is None and arm in ('stock','contrast','sham'),'one native history ticket')
  if role!='ONSET':return x,dict(status='other_phase',angle=0.)
  key=lesson.split('-',2)[2];req(key in self.sources and lesson not in self.events and len(self.events)<4096,'exact unique train source event')
  req(ticks and min(ticks)>self.last_tick and all(a<b for a,b in zip(ticks,ticks[1:])),'actual chronological source event')
  req(x.dtype==torch.float32 and x.shape==(516,) and bool(torch.isfinite(x).all()) and float(x.norm())>1e-8,'actual physical read feature')
  self.events.add(lesson);self.last_tick=ticks[-1];raw,group,marker=self.sources[key];u=x.double();en=u.norm();u=u/en
  prior=next((r for r in reversed(self.rows) if r['group']==group and r['marker']!=marker and r['raw']!=raw and r['source']!=key and r['tick']<ticks[0]),None)
  status='unpaired';meta=dict(status=status,angle=0.,source=key,body_group=group,query_marker=marker.hex(),source_raw_sha=raw,tick=ticks[-1])
  y=x
  if prior is not None:
   v=prior['read'].double();v=v/v.norm();z=u-v;z=z-(u@z)*u
   if float(z.norm())>1e-8:
    z=z/z.norm()
    # Deterministic reference-free tangential sham, orthogonal to real direction.
    a=torch.zeros_like(u);a[int(torch.argmin(u.abs()+z.abs()))]=1.;t=a-(a@u)*u-(a@z)*z
    if float(t.norm())>1e-8:
     t=t/t.norm()
     if arm!='stock':y=(en*(math.cos(THETA)*u+math.sin(THETA)*(z if arm=='contrast' else t))).float()
     status='qualified';meta.update(status=status,angle=THETA if arm!='stock'else 0.,prior_event=prior['event'],prior_tick=prior['tick'],prior_source=prior['source'],prior_sha=sha(prior['read']),prior_raw_sha=prior['raw'],real_sha=sha(z.float()),sham_sha=sha(t.float()),raw_cosine=float(u@v))
    else:status='degenerate'
   else:status='degenerate'
  meta['status']=status
  self.counts[status]+=1
  self.pending=dict(event=lesson,source=key,tick=ticks[-1],raw=raw,group=group,marker=marker,read=x.detach().clone())
  return y,meta
 def commit(self,loop,lesson,role,original_sha,w_after):
  self.check(loop)
  if role!='ONSET':req(self.pending is None,'no pending STOP history');return
  r=self.pending;req(r is not None and r['event']==lesson and sha(r['read'])==original_sha and type(w_after)is str and len(w_after)==64,'actual completed native writer receipt')
  r['W_after']=w_after;self.rows.append(r);self.pending=None;self.counts['committed']+=1
