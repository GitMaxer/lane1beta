"""Blue01 source-pinned, single-owner actual full-vocab context transport crossover."""
import argparse,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import role_native_pilot as orig
import stable_preflight as prior
import stable_source_panel as sp
import stable_scoped_query as sq
import scoped_writer as sw
import transport as ct
from acquired_position_runner import available
def req(v,m):
 if not v:raise RuntimeError(m)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(a,emit):
 req(all(sha(m.__file__)==h for m,h in(prior.PINS|orig.PINS).items()),"exact imported pilot source guards")
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=orig.ar.source(a.repo,a.assets)
 seed=sp.SEED;torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 start=time.monotonic();req(available()>=5033165,"resource start")
 def guard():req(time.monotonic()-start<1800 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and available()>=1572864,"bounded fresh owner")
 core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation="coincidence",collect_telemetry=False);writer=None
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
  events=sp.panel();decl,rows=prior.freeze(core,events);mapping={r['key']:r for r in rows};pin=nr.digest(core)
  req(core.chemistry.tick==0,"fresh native clock")
  emit(dict(stage="start",seed=seed,source=orig.ar.RUNTIME,torch=torch.__version__,owner=pin,cases=rows,source_declaration=decl,transport_sha=sha(ct.__file__),no_acquisition_claim=True))
  writer=sw.ScopedWriter(core,events);query=sq.QueryController(core,writer,"stable_role",emit)
  modes={m:ct.ContextTransport(query,m,emit)for m in ('off','context','sham')}
  def panel(keys,tag,mode,max_tokens=2):
   return orig.panel(core,Flat,[mapping[k]for k in keys],ids,nr,observe,GenerationCase,score_raw,tag,mode,modes[mode]if mode!='stock'else None,emit,guard,max_tokens=max_tokens)
  stock=panel(sp.TRAIN[:2],"off-reference","stock",1);repeat=panel(sp.TRAIN[:2],"off-repeat","stock",1)
  req(all(all(stock[k][f]==repeat[k][f]for f in("actual","ranks","receipts","events","owner_after"))for k in stock),"disabled path parity")
  ah,body=orig.anchor(core,rows,decl,stock,nr,seed);emit(dict(stage="initial_anchor",sha256=ah,body=body))
  req(nr.digest(core)==pin and len(writer.rows)==0 and core.chemistry.tick==0,"exact pristine owner")
  result=orig.train_wave(core,Flat,[mapping[k]for k in sp.TRAIN],Pair,1,"stable_role",writer,query,emit,nr,guard)
  req(result['physical_ticks']==40 and core.chemistry.tick==40,"fixed actual native training clock")
  req(len(writer.rows)==4 and len({r.receipt.key for r in writer.rows})==4,"actual distinct role-key rows")
  learned_pin=nr.digest(core);side=writer._digest_rows();wsha=nr.data_sha256(core.spiking_language_loop.w_projector)
  emit(dict(stage="trained_owner",owner=learned_pin,sidecar=side,W=wsha,clock=int(core.chemistry.tick),rows=len(writer.rows)))
  known=sp.TRAIN+sp.WRAPPER+sp.HELD_KNOWN;unsupported=sp.HELD_UNKNOWN+sp.NEGATIVE
  for mode in modes:panel(known,"known",mode)
  for mode in modes:panel(unsupported,"unsupported",mode)
  panel(known,"known-off-repeat","off")
  # Partner-only revocation on a separate wrapper prompt, preserving the selected
  # receipt and the trained row. No authority fabricated from a missing partner.
  partner_case=sp.WRAPPER[0];ev=writer.events[partner_case];selected=ev.selected();other=next(o for o in ev.occurrences if o!=selected)
  partner=writer.receipts[(partner_case,other)];selected_receipt=writer.receipts[(partner_case,selected)]
  req(writer.registry.current(partner)and writer.registry.current(selected_receipt),"current initial partner")
  writer.registry.revoke(partner.occurrence_id)
  req(writer.registry.current(selected_receipt)and not writer.registry.current(partner),"partner-only revocation")
  emit(dict(stage="partner_revocation",case=partner_case,partner=partner.occurrence_id,selected=selected_receipt.occurrence_id,epoch=writer.registry.epoch))
  for mode in modes:panel((partner_case,),"partner-revoked",mode)
  # Revoke the original persisted source proof so all three same-key requests
  # must refuse; the mechanical four-row bank remains physically intact.
  revoke=sp.TRAIN[0];ev=writer.events[revoke];rec=writer.receipts[(revoke,ev.selected())];writer.registry.revoke(rec.occurrence_id)
  emit(dict(stage="selected_revocation",case=revoke,receipt=rec.occurrence_id,epoch=writer.registry.epoch))
  for mode in modes:panel((revoke,sp.WRAPPER[0],sp.HELD_KNOWN[0]),"selected-revoked",mode)
  req(nr.digest(core)==learned_pin and nr.data_sha256(core.spiking_language_loop.w_projector)==wsha and writer._digest_rows()==side and len(writer.rows)==4 and core.chemistry.tick==40,"terminal exact trained owner and sidecar")
  emit(dict(stage="terminal",status="MECHANICAL_COMPLETE",seed=seed,owner=learned_pin,sidecar=side,W=wsha,clock=int(core.chemistry.tick),rows=len(writer.rows),release_permitted=False,semantic_claim=False,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,wall_s=time.monotonic()-start))
 finally:
  if writer is not None:writer.close()
  core.close()
def main():
 p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 a.repo=a.repo.resolve();a.assets=a.assets.resolve();req(not a.out.exists(),"unique output")
 written=0
 with a.out.open("x")as f:
  def emit(r):
   nonlocal written
   l=json.dumps(r,allow_nan=False,sort_keys=True,separators=(",",":"),ensure_ascii=True)+"\n";written+=len(l);req(written<=350*1024**2,"evidence bound");f.write(l);f.flush()
  try:run(a,emit)
  except BaseException as e:emit(dict(stage="terminal",status="FAIL",error_type=type(e).__name__,error=str(e),discarded_disposable_owner=True,release_permitted=False));raise
if __name__=="__main__":main()
