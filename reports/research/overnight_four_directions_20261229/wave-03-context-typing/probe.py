"""Detached controlled episodic owner disambiguation on full native physical ticks."""
import argparse,hashlib,json,subprocess,time
from pathlib import Path
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import runtime_source_sha256
PIN='4aa429014f4a06ddc96b5140081389e98d477b6b'
ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
# Controlled role assignments are chronology, not learned semantics.
FAMILIES=(
 ('The bank.', 'river water flows', 'financial account opens', 'river stream flows', 'a money account opens'),
 ('The crane.', 'bird flies', 'machine lifts', 'avian creature flies', 'lifting machine'),
 ('The seal.', 'ocean animal', 'official document', 'marine mammal', 'authorized paper'),
 ('The bat.', 'night mammal', 'baseball equipment', 'nocturnal mammal', 'sporting stick'),
 ('The spring.', 'coil compresses', 'season begins', 'metal coil contracts','springtime starts'),
 ('The bass.', 'music note sounds', 'fish swims', 'low pitched tone', 'aquatic fish'),
 ('The port.', 'network socket', 'harbor ship', 'computer connection', 'dock vessel'),
 ('The mouse.', 'small rodent', 'computer device', 'tiny mammal', 'pointing device'))
STATES={'central':(.5,.5,.5),'low':(.125,.125,.5),'high':(.875,.875,.5)}
DUMMY='unrelated daylight observation'
NOVEL='unseen purple mountain'
def digest(x):return hashlib.sha256(x).hexdigest()
def thash(x):return digest(x.detach().cpu().contiguous().numpy().tobytes())
def data(x):return x.detach().cpu().flatten().tolist()
def clock(c):return [int(c.chemistry.tick),int(c.moe_cortex.global_clock_tick),int(c.moe_cortex.synaptic_mesh.total_steps)]
def core(a,seed):
 c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
 return c
@torch.no_grad()
def capture(a,seed,history,source,state):
 c=core(a,seed);h=c.life.hippo.episodic;bundles=[]
 original=c.life.modulator_bundle
 def actuator(owner,bundle=None):
  out=original(owner,bundle)
  if bundle is not None:
   out.update(dict(zip(('ach','ne','da'),STATES[state])))
   bundles.append([float(out[k]) for k in ('ach','ne','da','ado','f_mod')])
  return out
 c.life.modulator_bundle=actuator
 rows=[]
 for text in [*history,source]:
  ids=c.encode_text(text);q=c.compute_stimulus_vec64(ids);before=clock(c);pre=h._context_ema.detach().clone()
  out=c.life.tick(c,q,hippocampal_learning_override=False);after=clock(c)
  assert [y-x for x,y in zip(before,after)]==[1,1,1] and torch.equal(c.life.action_context,q)
  assert len(out.zone_event_frames)==1 and int(out.zone_event_frames[0].tick_id)==after[0]
  z=c.life._last_hippo.hippo;post=h._context_ema.detach().clone()
  assert torch.equal(post,.7*pre+.3*z.ec.detach().mean(0))
  codes=h.modality_codes(z.ec,dg=z.dg,ca3=z.ca3,context=post)
  rows.append(dict(text=text,ids=ids,q=data(q),qsha=thash(q),pre=data(pre),post=data(post),ec=data(z.ec),codes=codes,clock=after,chem=bundles[-1]))
 assert int(c.spiking_language_loop.total_updates)==0 and not h.episodes and len(bundles)==len(rows)
 return rows
def vec(x):return torch.tensor(x,dtype=torch.float32)
def cos(a,b):
 a,b=vec(a),vec(b)
 if not a.norm() or not b.norm():return None
 return float(torch.nn.functional.cosine_similarity(a,b,dim=0))
def residual(rows):
 if len(rows)<3:return None
 return data(vec(rows[-2]['q'])-vec(rows[-3]['q']))
def receipt(rows):
 # Require contiguous real physical sources before current input.
 if len(rows)<3:return None
 w=rows[-3:]
 if any(any(b-a!=1 for a,b in zip(x['clock'],y['clock'])) for x,y in zip(w,w[1:])):return None
 return [x['ids'] for x in w]
def rank(scores):
 r=sorted(((i,s) for i,s in scores.items() if s is not None),key=lambda p:(-p[1],p[0]))
 if not r:return None
 if len(r)>1 and r[0][1]-r[1][1]<=1e-6:return None
 return r[0][0]
def gate(returned,owners,rows):
 rec=receipt(rows)
 # Metadata identifies all exact same-source candidates; never return
 # an episode absent from native candidate search.
 same={i for i,o in owners.items() if o['source']==rows[-1]['ids']}
 if not same or not same.issubset(returned) or rec is None:return None
 matched=[i for i in same if owners[i]['receipt']==rec]
 return matched[0] if len(matched)==1 else None
def codes(h,rows):
 t=rows[-1];dht=h.vsa_dht
 q=vec(t['q']);x=torch.nn.functional.pad(q.unsqueeze(0),(0,max(0,h.cfg.n_ec-q.numel())))[:,:h.cfg.n_ec]
 anchor=dht.vector_to_block_code(h.encode_ec(h._prepare_waking_ec(x)),0)
 r=residual(rows)
 prior=dht.vector_to_block_code(vec(t['pre']).unsqueeze(0),3)
 # Signed contrast from ordered observed source vectors, not owner ID.
 rcode=dht.vector_to_block_code(vec(r).unsqueeze(0),3) if r is not None else prior
 n=t['codes']
 return {'stock':n,'anchor':[anchor,*n[1:]],'pre':[anchor,*n[1:3],prior],'ordered':[anchor,*n[1:3],rcode]}
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
 assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
 assert {n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS}==ASSETS
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 out=[];banks_receipts=[];ticks=0;t0=time.monotonic()
 for seed in (71,72):
  h=core(a,seed).life.hippo.episodic
  banks={k:core(a,seed).life.hippo.episodic.vsa_dht for k in ('stock','anchor','pre','ordered')}
  owners={};targets={}
  # Alternate owner insertion direction between families to control tie bias.
  for family,(source,A,B,AA,BB) in enumerate(FAMILIES):
   for j in ([0,1] if family%2==0 else [1,0]):
    hist=[A,B] if j==0 else [B,A]
    rows=capture(a,seed,hist,source,'central');ticks+=len(rows)
    cs=codes(h,rows)
    e=[banks[k].store_composite_episode(v,salience=.5,ca1_mismatch=.1) for k,v in cs.items()]
    assert len(set(e))==1
    i=e[0];targets[family,j]=i
    owners[i]=dict(source=rows[-1]['ids'],receipt=receipt(rows),pre=rows[-1]['pre'],post=rows[-1]['post'],residual=residual(rows),rows=rows,family=family,order=j,codes=cs)
  banks_receipts.append(dict(seed=seed,owners=owners))
  for family,(source,A,B,AA,BB) in enumerate(FAMILIES):
   for j in (0,1):
    hist=[A,B] if j==0 else [B,A]
    alt=[AA,BB] if j==0 else [BB,AA]
    queries=[('repeat',hist,source,'central',True),('low',hist,source,'low',True),('high',hist,source,'high',True),('leading',[DUMMY,*hist],source,'central',True),('alternate',alt,source,'central',False),('missing',hist[-1:],source,'central',False),('replaced',[NOVEL,hist[-1]],source,'central',False),('unknown-source',hist,NOVEL,'central',False)]
    for variant,history,query,state,licensed in queries:
     rows=capture(a,seed,history,query,state);ticks+=len(rows);cs=codes(h,rows);target=targets[family,j] if licensed else None
     same=[i for i,o in owners.items() if o['source']==rows[-1]['ids']]
     results={}
     for k,v in cs.items():
      r=banks[k].retrieve_multiprobe(v,ca1_mismatch=.35,top_k=5)
      ret=r['top_episode_ids'];ret_same=[i for i in ret if i in same]
      scores={mode:{i:cos(rows[-1][mode] if mode!='residual' else residual(rows),owners[i][mode]) if mode!='residual' or residual(rows) is not None else None for i in ret_same} for mode in ('pre','post','residual')}
      results[k]=dict(returned=ret,scores=r['top_scores'],same=ret_same,top1=ret[0] if ret else None,gate=gate(ret,owners,rows),rank={m:rank(s) for m,s in scores.items()},cosine=scores,inspected=r['inspected_records'])
     out.append(dict(seed=seed,family=family,order=j,variant=variant,licensed=licensed,target=target,all_same=same,rows=rows,codes=cs,results=results))
   print(seed,family,'ticks',ticks,'sec',round(time.monotonic()-t0,1),flush=True)
 doc=dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=ASSETS,physical_ticks=ticks,sll_updates=0,banks=banks_receipts,observations=out,elapsed=time.monotonic()-t0)
 with a.out.open('x') as f:json.dump(doc,f,allow_nan=False,separators=(',',':'));f.write('\n')
 print('done',ticks,len(out))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
