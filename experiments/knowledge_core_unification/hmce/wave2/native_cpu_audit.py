import gzip,json,hashlib,collections,sys
from pathlib import Path
if len(sys.argv)!=2 or not __debug__:raise SystemExit('pass exact raw gzip, Python assertions enabled')
b=Path(sys.argv[1]).read_bytes();raw=gzip.decompress(b);r=[json.loads(l)for l in raw.splitlines()]; assert hashlib.sha256(b).hexdigest()=='45844a8578b2d6b8a8d7a21351d1945c382c87e0d0f488cb2911aa3dcf0ad751';assert hashlib.sha256(raw).hexdigest()=='89fabe0b942607d0b39696e2139f5958a380cd68f7eb0f12e15bb6bc9b1b795e'
d={};ev=0;eventless=0;train=0;upd=0;sil=0;recs=0;angle=0
for seed in (8311,8317):
 rs=[x for x in r if x['seed']==seed];st=rs[0];assert st['stage']=='start' and rs[-1]['stage']=='complete' and st['vocab']==50257
 cs={x['id']:x for x in st['cases']};out={}
 for i,mode in enumerate(('stock','typed','sham','opposite')):
  xs=rs[1+i*8:1+(i+1)*8]; assert [x['stage']for x in xs]==['before_A','train_A','after_A','train_B','after_B','fallback_stock','fallback_no_grant','arm_restored'];assert xs[0]['owner_sha']==xs[-1]['owner']==st['owner_sha'];assert xs[1]['final_W']==xs[3]['initial_W'];assert xs[1]['chemistry_tick']==8 and xs[3]['chemistry_tick']==16
  assert [x['ticks']for x in (xs[1],xs[3])]==[8,8]
  rr={}
  for k in (1,3):
   x=xs[k]; train+=x['ticks'];assert x['initial_W']!=x['final_W']
   t=x['training']; upd+=sum(z['spiking_token_updates']for z in t);sil+=sum(z['spiking_eventless_tokens']for z in t)
   assert all(z['response_tokens_trained']==z['eos_targets_trained']==0 for z in t)
   assert all(z['status']=='unknown' for z in x['routes']) if k==3 and mode!='stock' else True
  for k in (0,2,4,5,6):
   x=xs[k];z=x['report']; rows=z['rows'];rr[x['stage']]=[0,0,0,0];assert z['case_count']==len(rows)
   for a in rows:
    recs+=1; ds=a['raw_decisions'];ids=[t['argmax']for t in ds if t['eventful']];assert ids==a['decision_ids'];assert len(ds)==a['decision_count'];ev+=len(ids);eventless+=sum(not t['eventful']for t in ds)
    for t in ds:
     ph=t['physical_observation'];frames=ph['physical_frame_ticks'];assert frames==list(range(ph['tick_before']+1,ph['tick_after']+1))
    v=cs[a['case_id']];correct=a['decision_ids']==[v['target'],50256] and a['learned_eos'] and a['eventless_decisions']==0
    assert a['completed_correct']==correct
    rr[x['stage']][0]+=a['content_exact'];rr[x['stage']][1]+=correct;rr[x['stage']][2]+=bool(a['raw_decisions'] and a['raw_decisions'][0]['eventful']);rr[x['stage']][3]+=a['physical_ticks']
   assert sum(a['completed_correct']for a in rows)==z['completed_correct'] and sum(a['physical_ticks']for a in rows)==z['physical_ticks']
   for p in x['route_records']:
    assert not p['execution_permitted']
    if p['status']=='candidate_applied':angle=max(angle,abs(p['applied_degrees']-15))
    else:assert p['input_sha']==p['output_sha'] and p['applied_degrees']==0
  assert xs[5]['owner_sha']==xs[6]['owner_sha'] and xs[5]['report']['rows']==xs[6]['report']['rows']
  out[mode]=rr
 d[seed]=out
print(json.dumps(dict(results=d,train_ticks=train,updates=upd,eventless_teacher=sil,actual_eval_cases=recs,eventful_decisions=ev,eventless_decisions=eventless,angle_max=angle),sort_keys=True))
