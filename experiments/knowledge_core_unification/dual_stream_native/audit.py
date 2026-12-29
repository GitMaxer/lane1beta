#!/usr/bin/env python3
"""Independent stdlib audit of actual dual-stream mechanical receipts; no owner."""
import argparse,base64,hashlib,json,math,struct
from collections import Counter,defaultdict

MODES=('off','context','sham')
KNOWN=('trained','wrapper','partner')
EXPECTED={'trained':4,'wrapper':4,'partner':4,'unsupported':7,'revoked-partner':1,'revoked-selected':1}
ANCHOR='71e98e8e170677364f9ee85a5a940f2801729ce83d551bb3726246fb8e9ee679'
TRANSPORT='7bf48892de01525adb5304162f1186011d359a585536b42b12d3fa2d29c5908d'
def req(x,msg):
 if not x:raise RuntimeError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def raw(t,n):
 req(type(t)is dict and t['dtype']=='float32'and t['shape']==[n],'actual vector type/shape')
 b=base64.b64decode(t['b64'],validate=True);req(len(b)==4*n and sha(b)==t['sha256'],'actual vector SHA')
 v=struct.unpack(f'<{n}f',b);req(all(map(math.isfinite,v)),'actual finite vector');return v

def rank_bytes(r):
 if not r['eventful']:return None
 req(r['full_vocabulary_count']==50257,'actual full vocabulary')
 b=base64.b64decode(r['score_f32_b64'],validate=True);req(len(b)==4*50257 and sha(b)==r['score_f32_sha256'],'actual full score SHA')
 v=struct.unpack('<50257f',b);req(all(map(math.isfinite,v)),'nonfinite full scores')
 req(max(range(len(v)),key=v.__getitem__)==r['winner'],'actual raw score winner')
 if r['target'] is not None:req(1+sum(s>v[r['target']]for s in v)==r['rank'],'actual raw target rank')
 return r['score_f32_sha256']
def scoped(r,stage):return [e for e in r['scoped']if e['stage']==stage]
def event(r,stage):return [e for e in r['events']if e['stage']==stage]
def nontransport(r):return [e for e in r['scoped']if e['stage']not in ('context_transport','context_mix_raw')]
def same_physics(a,b):return all(a[f]==b[f]for f in ('actual','ranks','receipts','events','owner_after','sidecar_after')) and nontransport(a)==nontransport(b)
def prep(r):return [e for e in r['events']if e['stage']in ('preparation','selected_query','ca3_cleanup')or(e['stage']=='physical'and e['prep'])]

def check_panel(r):
 req(len(r['ranks'])==len(r['receipts'])==1,'one actual first decision')
 rr=r['ranks'][0];rc=r['receipts'][0];req(rr['position']==rc['position']==0 and rr['prefix']==rc['prefix']==[],'first actual position')
 score=rank_bytes(rr);req(rr['eventful']==rc['eventful'],'native event availability')
 phy=event(r,'physical');req(len(phy)==r['actual']['physical_ticks']and [p['tick']for p in phy]==list(range(phy[0]['before']+1,phy[-1]['tick']+1)),'contiguous physical clock')
 p0=event(r,'preparation');sel=event(r,'selected_query');dec=event(r,'decoder_component');req(len(p0)==len(sel)==len(dec)==1,'native preparation/decoder inventory')
 d=dec[0];req(d['tick']==rc['tick_after']and d['pos']==0 and d['prefix']==[],'actual decoder/tick join')
 for x in(p0[0]['q'],sel[0]['q'],d['q'],d['presented']):raw(x,64)
 raw(d['read'],516)
 req(p0[0]['q']==sel[0]['q']==d['q'],'original stable query preserved')
 steps=[p for p in phy if not p['prep']];req(steps and all(p['input']==d['presented']for p in steps),'actual transmitted feature entered native physical windows')
 selects=[x for x in scoped(r,'scoped_selected_row')if x['authority']];aps=[x for x in scoped(r,'scoped_apical')if x['row']is not None]
 row=selects[0]['row']if selects else None
 if row is not None:req(len(selects)==1 and sel[0]['indices']==[row]and aps and all(x['row']==row and x['trace_status']=='unique'for x in aps),'explicit selected row to actual apical trace')
 else:req(not aps and not sel[0]['indices'],'no hidden row/apical authority')
 transports=scoped(r,'context_transport');mixes=scoped(r,'context_mix_raw')
 tag=r['tag'];mode=tag.split('/')[-1]if '/'in tag else 'off'
 rec=dict(row=row,feature=rr['feature_sha256']if rr['eventful']else None,read=d['read']['sha256']if rr['eventful']else None,scores=score,presented=d['presented']['sha256'],winner=rr['winner']if rr['eventful']else None,eventful=rr['eventful'],transported=None,residual=None,native_mesh=None,applied=False)
 if mode=='off':req(not transports and not mixes,'OFF hook absent')
 else:
  req(len(transports)==1,'single causal transport call');t=transports[0]
  req(t['mode']==mode and t['selected_row']==row and t['actual_transmitted']==d['presented']['sha256']and not t['authority_created']and not t['execution_permitted'],'transport-to-actual-native-input join')
  if row is not None:req(t['stable_query']==sel[0]['q']['sha256'],'unchanged selected raw query bytes')
  if mixes:
   req(len(mixes)==1,'one actual mix observation');m=mixes[0];x=raw(m['native'],64);rvec=raw(m['residual'],64);y=raw(m['transported'],64)
   req(m['mode']==mode and m['applied']==t['applied']and m['native']['sha256']==t['native_mesh']and m['residual']['sha256']==t['context_residual']and m['transported']['sha256']==t['transported_mesh'],'actual mix operand join')
   if t['applied']:
    nx=math.sqrt(sum(v*v for v in x));ny=math.sqrt(sum(v*v for v in y));cos=sum(a*b for a,b in zip(x,y))/(nx*ny)
    req(abs(nx-ny)<2e-6 and abs(cos-math.cos(.125))<2e-6 and t['angle']==.125,'actual matched norm/angle')
   else:req(m['native']==m['transported'] and t['angle']==0,'degenerate exact no-op')
  else:req(not t['applied'] and t['native_mesh']==t['transported_mesh']and t['context_residual']is None,'negative exact analog pass-through')
  rec.update(transported=t['transported_mesh'],residual=t['context_residual'],native_mesh=t['native_mesh'],applied=t['applied'],reason=t['reason'])
 return rec

def audit(path):
 h=hashlib.sha256();inventory=Counter();panels={};rows=defaultdict(list);start=terminal=None
 with open(path,'rb')as f:
  for line in f:
   h.update(line);x=json.loads(line);st=x['stage'];inventory[st]+=1
   if st=='panel':
    key=(x['tag'],x['key']);req(key not in panels,'duplicate actual panel');panels[key]=x
   elif st in ('start','terminal','initial_anchor','post_anchor','rewind','training','scoped_ca3_write','ca3_write','scoped_native_trace','revoke_partner','revoke_selected','historical_post_reference'):rows[st].append(x)
 req(len(rows['start'])==len(rows['terminal'])==1,'one actual start/terminal');start=rows['start'][0];terminal=rows['terminal'][0]
 if terminal['status']!='MECHANICAL_COMPLETE_AUDIT_PENDING':return dict(status='NOT_QUALIFIED',raw_sha=h.hexdigest(),terminal=terminal,stage_counts=inventory)
 req(start['seed']==2947 and start['transport_sha']==TRANSPORT and start['max_tokens']==1 and terminal['physical_train_ticks']==40 and terminal['rows']==4 and not terminal['acquisition_claim']and not terminal['release_permitted'],'fixed actual mechanical scope')
 ia=rows['initial_anchor'][0];req(sha(json.dumps(ia['body'],sort_keys=True,separators=(',',':'),allow_nan=False).encode())==ia['sha256']==ANCHOR and ia['body']['owner']==start['owner'],'exact historical pristine anchor')
 tr=rows['training'];w=rows['scoped_ca3_write'];aw=rows['ca3_write'];t=rows['scoped_native_trace'];req(len(tr)==1 and tr[0]['physical_ticks']==40 and tr[0]['expected_positions']==8 and tr[0]['scored']+tr[0]['eventless']==8 and len(w)==len(aw)==len(t)==4,'actual four lessons/write inventory')
 req({a['row']for a in w}==set(range(4))and len({tuple(a['key'])for a in w})==4 and all(a['admission']=='APPEND'for a in w),'actual four scoped row writes')
 for a,b,c in zip(w,aw,t):req(a['source']==b['key']==c['source']and a['row']==b['selected']==c['row']and c['status']=='unique'and a['input_stimulus_ids']==b['stimulus_ids'] and a['training_response_content_ids']==b['response_content_ids'],'actual write/trace lineage')
 for a,b in zip(w,w[1:]):req(a['bank_after']==b['bank_before'],'bank write chain')
 pa=rows['post_anchor'][0];req(pa['clock']==40 and pa['owner']==terminal['post_owner']and all(pa[f]==terminal[f]for f in ('W','bank','sidecar','clock')),'post owner exact pin')
 req(len(rows['rewind'])==18 and {(x['family'],x['mode'])for x in rows['rewind']}=={(f,m)for f in EXPECTED for m in MODES},'exact paired rewind inventory')
 for r in rows['rewind']:req(all(r[f]==pa[f]for f in ('owner','W','bank','sidecar','clock')),'exact actual owner/W/clock/bank rewind')
 req(len(rows['revoke_partner'])==len(rows['revoke_selected'])==1,'actual sequential revocations');rp=rows['revoke_partner'][0];rs=rows['revoke_selected'][0];req(rp['source']==rs['source']and rp['selected']==rs['selected']and rp['partner']!=rp['selected']and rp['registry_epoch']==pa['registry_epoch']+1 and rs['registry_epoch']==rp['registry_epoch']+1==terminal['registry_epoch'],'exact partner/selected revision epochs')
 expected={'off-reference':2,'off-repeat':2,**{f'{f}/{m}':n for f,n in EXPECTED.items()for m in MODES}}
 req(Counter(k[0]for k in panels)==expected,'fixed panel inventory')
 records={k:check_panel(v)for k,v in panels.items()}
 source_decl={d['source_id']:d for d in start['source_declaration']};writer_keys={a['row']:tuple(a['key'])for a in w};by=defaultdict(dict);negative=0;paired=[]
 for (tag,key),off in panels.items():
  if tag=='off-reference':req(same_physics(off,panels['off-repeat',key])and off['owner_after']==start['owner'],'pristine OFF repeat exact');continue
  if not tag.endswith('/off'):continue
  family=tag.split('/')[0];arms={m:panels[family+'/'+m,key]for m in MODES};rec={m:records[family+'/'+m,key]for m in MODES}
  for r in arms.values():req(r['owner_after']==pa['owner']and r['sidecar_after']==pa['sidecar'],'actual post owner restored each panel')
  req(all(prep(r)==prep(off) and nontransport(r)==nontransport(off)for r in arms.values()),'native identity/prefill/apical exact all arms')
  if family in KNOWN:
   req(rec['off']['row'] is not None and all(x['row']==rec['off']['row']for x in rec.values()),'known current source role row')
   d=source_decl[key];occ=[o for o in d['occurrences']if o['role']==d['requested_role']];req(len(occ)==1,'unique observed role source')
   key_role=(d['requested_role'],occ[0]['literal']);req(writer_keys[rec['off']['row']]==('note_transfer_v1',key_role[0],'person',key_role[1]),'exact source role/identity row provenance');by[key_role][family]=rec
   req(rec['context']['residual']==rec['sham']['residual'] and rec['context']['native_mesh']==rec['sham']['native_mesh'],'same actual residual/native mesh across context and sham')
  else:
   req(all(not rec[m]['applied']for m in MODES)and same_physics(off,arms['context'])and same_physics(off,arms['sham']),'negative exact no-op')
   if family=='revoked-partner':req(rec['off']['row'] is not None,'partner-only revoke preserves identity authority')
   else:req(rec['off']['row'] is None,'unknown/revoked selected cannot issue row')
   negative+=1
  paired.append(dict(family=family,key=key,arms=rec))
 req(len(by)==4 and all(set(v)==set(KNOWN)for v in by.values()),'four same-key context triplets')
 triplets=[]
 for key,fams in sorted(by.items()):
  result={m:{stage:len({fams[f][m][stage]for f in KNOWN if fams[f][m][stage]is not None})for stage in ('presented','feature','read','scores','residual')}for m in MODES}
  triplets.append(dict(role=key[0],identity=key[1],distinct=result))
 gate=all(t['distinct']['off']['read']==t['distinct']['off']['scores']==1 and t['distinct']['context']['read']==t['distinct']['context']['scores']==3 and t['distinct']['sham']['read']==t['distinct']['sham']['scores']==1 for t in triplets)and all(p['arms']['context']['applied']and p['arms']['sham']['applied']for p in paired if p['family']in KNOWN)
 return dict(status='MECHANICAL_AUDIT_PASS_CONTEXT_GATE'if gate else 'MECHANICAL_AUDIT_PASS_CONTEXT_GATE_NOT_MET',raw_sha=h.hexdigest(),actual_panels=len(panels),full_scores_verified=sum(v['eventful']for v in records.values()),physical_train_ticks=40,eval_ticks=sum(v['actual']['physical_ticks']for v in panels.values()),negative_pairs=negative,triplets=triplets,paired=paired,stage_counts=inventory,acquisition_claim=False,release_permitted=False)

def main():
 p=argparse.ArgumentParser();p.add_argument('raw');p.add_argument('--out');a=p.parse_args();r=audit(a.raw);s=json.dumps(r,sort_keys=True,allow_nan=False,indent=2)+'\n'
 if a.out:
  with open(a.out,'x')as f:f.write(s)
 else:print(s,end='')
if __name__=='__main__':main()
