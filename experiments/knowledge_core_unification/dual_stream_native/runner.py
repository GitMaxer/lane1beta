#!/usr/bin/env python3
"""Seed2947 actual stable-role acquisition, exact rewind token-context test. No A96/B."""
import argparse, contextlib, hashlib, json, random, resource, time
from pathlib import Path
import numpy as np
import stable_preflight as prior
import stable_source_panel as sp
import stable_scoped_query as sq
import scoped_writer as sw
import role_native_pilot as orig
import transport as ct
from fresh_source_alias_capture import tensor as pack
from acquired_position_runner import available

PINS={prior:'7a6b568e731c1b16055bcbfe9d8fc98e7b392d48be0dfa160bc76e4216818520',ct:'7bf48892de01525adb5304162f1186011d359a585536b42b12d3fa2d29c5908d'}
MODES=('off','context','sham')
def req(x,msg):
 if not x:raise RuntimeError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
class ObservedTransport(ct.ContextTransport):
 """Record actual mix operands, observational only; continue exact candidate."""
 @contextlib.contextmanager
 def scope(self,training=False):
  req(not training,'read-only context qualification')
  if self.mode=='off':
   with super().scope(training=training):yield
   return
  native=ct.mix_native
  def observed(x,r,mode):
   y,applied=native(x,r,mode)
   self.emit(dict(stage='context_mix_raw',mode=mode,applied=applied,native=pack(x),residual=pack(r),transported=pack(y)))
   return y,applied
  with ct.temporary(ct,'mix_native',observed),super().scope(training=training):yield

def run(a,emit):
 req(all(sha(Path(m.__file__).read_bytes())==h for m,h in(PINS|prior.PINS|orig.PINS).items()),'exact helper source guard')
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=orig.ar.source(a.repo,a.assets)
 seed=sp.SEED;torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 start=time.monotonic();req(available()>=5033165,'resource start')
 def guard():req(time.monotonic()-start<900 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and available()>=1572864,'bounded fresh owner')
 core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False);writer=None
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
  events=sp.panel();decl,rows=prior.freeze(core,events);mapping={r['key']:r for r in rows};pin=nr.digest(core)
  req(core.chemistry.tick==0,'fresh native clock')
  emit(dict(stage='start',seed=seed,source=orig.ar.RUNTIME,owner=pin,cases=rows,source_declaration=decl,transport_sha=PINS[ct],modes=MODES,max_tokens=1,acquisition_claim=False))
  writer=sw.ScopedWriter(core,events);query=sq.QueryController(core,writer,'stable_role',emit)
  def panel(keys,tag,mode='stable_role',controller=query):
   return orig.panel(core,Flat,[mapping[k]for k in keys],ids,nr,observe,GenerationCase,score_raw,tag,mode,controller,emit,guard,max_tokens=1)
  stock=panel(sp.TRAIN[:2],'off-reference','stock',None);repeat=panel(sp.TRAIN[:2],'off-repeat','stock',None)
  req(all(all(stock[k][f]==repeat[k][f]for f in ('actual','ranks','receipts','events','owner_after'))for k in stock),'disabled pristine parity')
  ah,body=orig.anchor(core,rows,decl,stock,nr,seed);emit(dict(stage='initial_anchor',sha256=ah,body=body))
  req(ah==a.stock_anchor_sha,'exact prior stable2947 stock anchor mismatch')
  req(nr.digest(core)==pin and len(writer.rows)==0 and core.chemistry.tick==0,'exact pristine owner')
  result=orig.train_wave(core,Flat,[mapping[k]for k in sp.TRAIN],Pair,1,'stable_role',writer,query,emit,nr,guard)
  req(result['physical_ticks']==40 and core.chemistry.tick==40,'fixed actual native training clock')
  req(len(writer.rows)==4 and len({r.receipt.key for r in writer.rows})==4,'actual distinct role-key rows')
  anchor=dict(owner=nr.digest(core),W=nr.data_sha256(core.spiking_language_loop.w_projector),clock=int(core.chemistry.tick),sidecar=writer._digest_rows(),bank=sw.capture_bank(writer.ro).digest(),registry_epoch=writer.registry.epoch)
  emit(dict(stage='post_anchor',**anchor));emit(dict(stage='historical_post_reference',prior_owner=a.post_owner_sha,actual_owner=anchor['owner'],exact_cross_process_match=anchor['owner']==a.post_owner_sha,qualification='same_owner_rewind_only'))
  def exact_return():
   req(nr.digest(core)==anchor['owner']and nr.data_sha256(core.spiking_language_loop.w_projector)==anchor['W']and core.chemistry.tick==anchor['clock']and writer._digest_rows()==anchor['sidecar']and sw.capture_bank(writer.ro).digest()==anchor['bank'],'actual owner/W/clock/bank exact rewind')
  controls={m:ObservedTransport(query,m,emit)for m in MODES}
  for family,keys in (('trained',sp.TRAIN),('wrapper',sp.WRAPPER),('partner',sp.HELD_KNOWN),('unsupported',sp.HELD_UNKNOWN+sp.NEGATIVE)):
   for mode in MODES:
    panel(keys,f'{family}/{mode}',controller=controls[mode]);exact_return()
    emit(dict(stage='rewind',family=family,mode=mode,owner=anchor['owner'],W=anchor['W'],clock=anchor['clock'],bank=anchor['bank'],sidecar=anchor['sidecar'],registry_epoch=writer.registry.epoch))
  # Revoke *only* partner occurrence for a source with acquired selected key.
  # Original stable controller can still choose its selected row; separate
  # context transport must not use revoked partner. No source response IDs.
  key=sp.TRAIN[0];event=writer.events[key];chosen=event.selected();partner=next(o for o in event.occurrences if o is not chosen)
  selected_receipt=writer.receipts[(key,chosen)];partner_receipt=writer.receipts[(key,partner)]
  req(writer.registry.current(selected_receipt)and writer.registry.current(partner_receipt),'actual current partner pre-revocation')
  writer.registry.revoke(partner_receipt.occurrence_id);req(writer.registry.current(selected_receipt)and not writer.registry.current(partner_receipt),'partner-only revocation')
  emit(dict(stage='revoke_partner',source=key,partner=partner_receipt.occurrence_id,selected=selected_receipt.occurrence_id,registry_epoch=writer.registry.epoch))
  for mode in MODES:
   panel((key,),f'revoked-partner/{mode}',controller=controls[mode]);exact_return()
   emit(dict(stage='rewind',family='revoked-partner',mode=mode,owner=anchor['owner'],W=anchor['W'],clock=anchor['clock'],bank=anchor['bank'],sidecar=anchor['sidecar'],registry_epoch=writer.registry.epoch))
  writer.registry.revoke(selected_receipt.occurrence_id);req(not writer.registry.current(selected_receipt),'selected revocation')
  emit(dict(stage='revoke_selected',source=key,selected=selected_receipt.occurrence_id,registry_epoch=writer.registry.epoch))
  for mode in MODES:
   panel((key,),f'revoked-selected/{mode}',controller=controls[mode]);exact_return()
   emit(dict(stage='rewind',family='revoked-selected',mode=mode,owner=anchor['owner'],W=anchor['W'],clock=anchor['clock'],bank=anchor['bank'],sidecar=anchor['sidecar'],registry_epoch=writer.registry.epoch))
  emit(dict(stage='terminal',status='MECHANICAL_COMPLETE_AUDIT_PENDING',seed=seed,physical_train_ticks=40,rows=len(writer.rows),post_owner=anchor['owner'],W=anchor['W'],clock=anchor['clock'],bank=anchor['bank'],sidecar=anchor['sidecar'],registry_epoch=writer.registry.epoch,release_permitted=False,acquisition_claim=False,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,wall_s=time.monotonic()-start))
 finally:
  if writer is not None:writer.close()
  core.close()
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--stock-anchor-sha',required=True);p.add_argument('--post-owner-sha',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 a.repo=a.repo.resolve();a.assets=a.assets.resolve();req(not a.out.exists(),'unique output');req(all(len(h)==64 and all(c in '0123456789abcdef'for c in h)for h in(a.stock_anchor_sha,a.post_owner_sha)),'exact prior hash pins')
 written=0
 with a.out.open('x')as f:
  def emit(r):
   nonlocal written
   l=json.dumps(r,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n';written+=len(l);req(written<=350*1024**2,'evidence bound');f.write(l);f.flush()
  try:run(a,emit)
  except BaseException as e:emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,error=str(e),discarded_disposable_owner=True,release_permitted=False));raise
if __name__=='__main__':main()
