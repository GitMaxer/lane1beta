#!/usr/bin/env python3
"""Additive V23 field-export diagnostic. Original strict comparator retained.
No native model changes; source_cue old/kernel only, exactly original schedule.
Do not launch without explicitly reserved owner slot and prospective manifest.
"""
from __future__ import annotations
import argparse,gzip,hashlib,inspect,json,resource,textwrap
from pathlib import Path
import run_native_v23_parity as original
from native_hmce_core_v23 import canon,sha,need
from owner_diff_v12c import snapshot_fields

HERE=Path(__file__).resolve().parent
PINS={
 'run_native_v23_parity.py':'3e0342d3255c051a0043456386cd45db98bda6d281dd3614bf5eb2ce27e4ad06',
 'native_hmce_core_v23.py':'dc57b88265f120e4cdfe10a605a9f2b581392e77d35161f89c80b9a1471c9034',
 'owner_diff_v12c.py':'bc9073d9ec998398f8d13662c65a988b031541e45b644e70de21e4fb33ee52cd',
}
MODES=('source_cue',)
TRAIN_NEEDLE="     need(t['physical_ticks']==80 and len(psco.rows)==16,'fixed 8 native teacher lessons /80 physical ticks')"
TERMINAL_NEEDLE="emit(dict(stage='terminal',status='COMPLETE_ACTUAL_PARITY',modes=MODES,parity=True,free_panels=80,train_lessons=32,train_ticks=320,same_pristine=rt.nr.digest(core)==owner,independent_efficacy=False,release_permitted=False))"
STRICT_NEEDLE="need(reference is not None and comparison==reference,'actual packaged kernel vs exact old donor parity failed (retain raw, no retry)')"

def file_hash(path):
 h=hashlib.sha256();n=0
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b);n+=len(b)
 return h.hexdigest(),n

def export_payload(path,fields):
 """Durable exact canonical typed field tree; no native state reconstruction.
 Tensor leaves contain native dtype/shape/content digest, not live tensors.
 Hash every uncompressed byte; stream without a second giant canonical string.
 """
 need(type(fields)is dict and type(fields['n'])is int and fields['n']==len(fields['fields']) and fields['fields']['[]']['sha']==fields['field_merkle'],'complete native typed field tree')
 h=hashlib.sha256();n=0;enc=json.JSONEncoder(ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
 with path.open('xb')as f:
  with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0,compresslevel=6)as g:
   buf=bytearray()
   for item in enc.iterencode(fields):
    buf.extend(item.encode('utf-8'))
    if len(buf)>=1<<20:h.update(buf);n+=len(buf);g.write(buf);buf.clear()
   if buf:h.update(buf);n+=len(buf);g.write(buf)
 gz,m=file_hash(path);return dict(file=path.name,raw_sha=h.hexdigest(),raw_bytes=n,gzip_sha=gz,gzip_bytes=m,fields=fields['n'],field_merkle=fields['field_merkle'],raw_owner=fields['raw_owner'])

def field_observer(rt,core,scope,mode,impl,folder,emit,guard):
 need(mode=='source_cue'and impl in ('old','kernel_v23'),'only frozen source_cue old/kernel field witness');guard();need(rt.g11.rn.ar.available()>=2097152,'additional bounded field export headroom; original active memory guard unchanged')
 before=original.cap_nr(rt,core,scope.gate,scope.charts.get(mode));need(before['clock']==80 and before['chart']is None,'exact post ordinary source_cue training before any post read')
 # Same reuse-tensor export as nr.digest; neither mutate nor reload state.
 # No timestamp or cache normalization; original raw SHA remains separate.
 snap=core.export_runtime_state(reuse_tensors=True,versions={});fields=snapshot_fields(snap,rt.nr.data_sha256);need(fields['raw_owner']==before['owner'],'typed full native state matches actual raw owner before field witness');del snap;guard()
 ix=export_payload(folder/(impl+'.post.fields.json.gz'),fields);del fields
 after=original.cap_nr(rt,core,scope.gate,scope.charts.get(mode));exact=after==before
 # Emit actual durable export and both stamps even if the read-only witness
 # itself failed; preserve evidence rather than leave an unindexed artifact.
 emit(dict(stage='typed_owner_fields',mode=mode,implementation=impl,stamp_before=before,stamp_after=after,field_index=ix,read_only_exact=exact,scope='posttraining before any free post panel; exact raw, no normalization or waiver',raw_strict_parity_waived=False,execution_permitted=False));need(exact,'read-only field witness exact actual raw owner/W/clock/row/chart/RNG');guard()

def compile_driver():
 need(all(sha((HERE/n).read_bytes())==v for n,v in PINS.items()),'exact frozen V23 parity and typed owner export sources')
 s=textwrap.dedent(inspect.getsource(original.run));need(s.count(TRAIN_NEEDLE)==s.count(TERMINAL_NEEDLE)==s.count(STRICT_NEEDLE)==1,'exact unique original training/terminal/strict comparator seam')
 z=s.replace(TRAIN_NEEDLE,TRAIN_NEEDLE+"\n     _field_observer(rt,core,scope,mode,impl,a.fields,emit,guard)",1).replace(TERMINAL_NEEDLE,"emit(dict(stage='terminal',status='COMPLETE_ACTUAL_FIELD_EXPORT_PARITY',modes=MODES,parity=True,free_panels=40,train_lessons=16,train_ticks=160,same_pristine=rt.nr.digest(core)==owner,independent_efficacy=False,release_permitted=False,raw_strict_parity_waived=False))",1)
 need(z.count(STRICT_NEEDLE)==1,'original strict comparison unchanged');ns=dict(vars(original));ns['MODES']=MODES;ns['_field_observer']=field_observer;exec(compile(z,'<V23 field export additive exact original run seam>','exec'),ns)
 return ns['run'],dict(original_function_sha=sha(s.encode()),additive_function_sha=sha(z.encode()),original_runner_sha=PINS['run_native_v23_parity.py'],mode_subset=MODES,strict_comparator_unchanged=True,source_schedule_unchanged=True,model_changes=False,raw_strict_parity_waived=False)

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',type=Path);p.add_argument('--fields',type=Path);p.add_argument('--verify-only',action='store_true');a=p.parse_args();run,pin=compile_driver();S,A,train,checks=original.plan()
 if a.verify_only:
  need(a.out is None and a.fields is None,'verification only no output owner or field export');print(json.dumps(dict(owner_allocated=False,plan=pin,teacher_schedule=train,checks=checks),sort_keys=True));return
 need(a.out is not None and a.fields is not None,'fresh explicit raw and durable field export paths');a.fields.mkdir(exist_ok=False,parents=True);written=0
 with a.out.open('x')as f:
  def emit(r):
   nonlocal written
   if r.get('stage')=='start':r=dict(r,field_export_protocol='V23_field_export_only_source_cue',field_driver_pin=pin)
   l=canon(r)+b'\n';written+=len(l);need(written<=512*1024**2,'unchanged original bounded raw receipt budget');f.write(l.decode());f.flush()
  try:run(a,emit)
  except BaseException as e:emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,reason=str(e),release_permitted=False,raw_strict_parity_waived=False));raise
if __name__=='__main__':main()
