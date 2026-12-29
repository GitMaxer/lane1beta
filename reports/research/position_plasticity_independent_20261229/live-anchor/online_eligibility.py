"""Training-only two-generation local eligibility memory; no query-derived anchor."""
import argparse,hashlib,json
from pathlib import Path
import torch
from direction_credit import run as historical_run
from independent_run import edit
from probe import sha

class Bank:
    def __init__(self):self.slots={};self.last_tick=-1
    def record(self,z,x):
        if not z['used']:
            assert z['status']!='scored';return
        assert z['status']=='scored' and z['fresh'] and sha(x)==z['read_sha'] and z['tick']>self.last_tick
        w,i,p=z['key'];key=(i,p,z['target']);assert len(self.slots)<7 or key in self.slots
        a=self.slots.setdefault(key,[]);a.append((dict(wave=w,i=i,pos=p,target=z['target'],tick=z['tick'],read_sha=z['read_sha']),x.detach().clone()));del a[:-2];self.last_tick=z['tick']
    def rows(self):
        seq=[(r,x) for key in sorted(self.slots) for r,x in self.slots[key]];assert len(seq)<=14
        return seq
    def view(self):return [r.copy() for r,x in self.rows()]

def run(a):
 bank=Bank()
 def bank_record(z,x):bank.record(z,x)
 def bank_active(ids):
  rows=bank.rows();return [x for r,x in rows],[ids.index(r['target']) for r,x in rows],bank.view()
 f=edit(historical_run,[
  ("events.append(z);return r","events.append(z);bank_record(z,st['current']);return r"),
  ("X=torch.stack(capture['anchor_x']+[features]);ts=torch.tensor(capture['anchor_t']+[ids.index(st['target'])]);","bx,bt,bk=bank_active(ids);assert all(r['tick']<capture['contract'].event['tick'] for r in bk);X=torch.stack(bx+[features]);ts=torch.tensor(bt+[ids.index(st['target'])]);"),
  ("rec=dict(key=list(key),target=st['target'],","rec=dict(key=list(key),bank_keys=bk,target=st['target'],"),
  ("l=c.spiking_language_loop;ids=list(l.token_ids);ax=[];at=[];ak=[]\n   for q in qs:\n    if q['teacher'] and q['history_index']==0:\n     for r in q['rows']:\n      assert r['correct_prefix']\n      if r['fresh']:\n       u=torch.tensor(r['read'],dtype=l.w_projector.dtype);assert sha(u@l.w_projector)==r['logit_sha'];ax.append(u);at.append(ids.index(r['target']));ak.append([q['i'],r['pos'],r['target'],r['read_sha']])\n   capture.update(anchor_x=ax,anchor_t=at,anchor_keys=ak,ids=ids)","l=c.spiking_language_loop;ids=list(l.token_ids);_,_,ak=bank_active(ids);capture.update(anchor_keys=ak,ids=ids)")
 ],"online-legal-eligibility",dict(bank_record=bank_record,bank_active=bank_active))
 r=f(a);r['bank_policy']='latest_two_per_genuine_owned_scored_case_position_target';r['final_bank']=bank.view()
 # Reconstruct exact receipt history independently: every bank member must refer to a genuine preceding event, same target and read digest.
 expected={};n=0;iv={tuple(x['key']):x for x in r['interventions']};last=-1
 for z in r['events']:
  w,i,p=z['key'];key=(i,p,z['target']);assert z['tick']>last;last=z['tick']
  if z['used']:
   assert z['fresh'] and z['status']=='scored'
   if w>a.boundary:
    got=iv[(w,i,p)];view=[q for k in sorted(expected) for q in expected[k]];assert got['bank_keys']==view and len(view)<=14;n+=1
   val=dict(wave=w,i=i,pos=p,target=z['target'],tick=z['tick'],read_sha=z['read_sha']);arr=expected.setdefault(key,[]);arr.append(val);del arr[:-2]
  else:assert (w,i,p) not in iv
 assert n==len(iv) and r['final_bank']==[q for k in sorted(expected) for q in expected[k]]
 return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=(302,304),required=True);p.add_argument('--boundary',type=int,choices=(2,8),required=True);p.add_argument('--mode',choices=('direction','sham'),required=True);a=p.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);a.assets=a.assets.resolve();a.raw=a.raw.resolve();a.prior=a.prior.resolve();a.out=a.out.resolve();a.dir=a.raw
 r=run(a);f=a.out/f'{a.seed}_{a.boundary}_{a.mode}.json';f.write_text(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,a.boundary,a.mode,r['physical_ticks'],r['scored'],hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
