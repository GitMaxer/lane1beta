"""G13e native spiking-only teacher seam with exact observed source-memory authority.
No external decoder, forced target, row, phase or update. Candidate only after G13d control.
"""
from __future__ import annotations
import inspect,textwrap,json,contextlib,functools
import torch
from source_protocol_common import canonical,sha,require
from chronology_native_bridge import digest,tensor,hook
from chronological_source_protocol import parse
from event_only_admission import MEMORY_FIELDS,ledger_route_join
from audit_g13c_repeated_exact_bpe import repeated_view

INPUT_MODE='full_descriptive';SEED=3665;TEACHER_ARMS=('ordered','reverse','stock');SOURCE_MEMORY_FIELDS=(*MEMORY_FIELDS,'w_episode_trace','w_episode_trace_len')
class RouteRefused(RuntimeError):pass

def verify_authority_choice(g13d_audit):
 s=g13d_audit['summary'][INPUT_MODE];typed=g13d_audit['actual_filter_counts'][INPUT_MODE][INPUT_MODE]['typed_cleanup'];require(g13d_audit['terminal']=='COMPLETE_MIXED_SOURCE_AUTHORITY_DIAGNOSTIC'and g13d_audit['native_language_training_ticks']==0 and s['qualified_observations']==s['full_typed_observations']==s['actual_rows']==s['writes']==s['qualified_routes']==s['fully_typed_routes']==12 and s['ambiguous_rows']==0 and typed['clauses']==typed['full_typed']==24,'predeclared full descriptive actual source/route authority gate');return dict(input_mode=INPUT_MODE,actual_g13d_raw_sha=g13d_audit['raw_sha256'],full_source=12,full_cleanup=24,rows=12,qualified_routes=12,claim='authority only; no clean full-both sham specificity')

def source_design(packet):
 rows=packet['rows'];source_map={r['source_id']:r for r in rows};first=[r for r in rows if r['bits'][2]==0];train=[r for r in first if r['bits'][1]==0 and r['group']<4];base=[r for r in first if r['bits'][1]==0];last=[r for r in rows if r['bits'][1:]==[0,1]];require(len(first)==24 and len(train)==8 and len(base)==len(last)==12 and len({r['group']for r in train})==4,'fixed FIT/CAL native query-first and held ref/template source panels');return source_map,train,first,base,last

def visible_teacher(source):
 # Trainer/evaluation only. Not called by source geometry, admission or retrieval.
 f=parse(source['raw'].encode());marker=f['query']['marker']['literal'];require(marker in ('first','last'),'literal observed query marker');return f['events'][0 if marker=='first'else 1]['label']['literal']

def teacher_schedule(train,wave):
 require(wave in range(1,7)and len(train)==8,'fixed six balanced native teacher passes');return [train[(i*5+wave)%8]for i in range(8)]

def source_fingerprint(ro,ledger):
 return dict(memory={k:dict(dtype=str(getattr(ro,k).dtype),shape=list(getattr(ro,k).shape),sha256=digest(getattr(ro,k)))for k in SOURCE_MEMORY_FIELDS},links=canonical(getattr(ro,'w_ca3_episode_links',{})),rows=len(ro.w_ca3_attractors),trace_status=[ro.episode_trace_status(i)for i in range(len(ro.w_ca3_attractors))],ledger=ledger.sha())

def assert_source_authority(ro,ledger,pin):
 current=source_fingerprint(ro,ledger);require(current==pin and current['rows']==12 and current['trace_status']==['missing']*12 and len(ledger.rows)==12 and all(len(v)==1 for v in ledger.rows.values()),'actual observed CA3/SDR/trace/source authority unchanged');return current

def compile_spiking_train(original):
 src=textwrap.dedent(inspect.getsource(inspect.unwrap(original)));needle='training_modules=("spiking","dendritic","hippocampus")';require(src.count(needle)==1,'exact native ordinary trainer module selection seam');changed=src.replace(needle,'training_modules=("spiking",)',1);ns=dict(original.__globals__);exec(compile(changed,inspect.getsourcefile(original)or'<G13e>','exec'),ns);return ns['train'],dict(native_train_sha=sha(src.encode()),spiking_only_train_sha=sha(changed.encode()),native_module_selection=['spiking'],source_memory_writer_forbidden_by_ordinary_module_choice=True)

@contextlib.contextmanager
def prep_options_scope(core,emit):
 """Actual native forwarded query concept labels and order-derived motor package."""
 old=core._prepare_language_sequence
 @functools.wraps(old)
 def prep(q,clause_poles=None,*a,**kw):
  p=[q]if clause_poles is None else list(clause_poles);motor=torch.nn.functional.normalize(torch.roll(p[-1],shifts=1,dims=-1),p=2,dim=-1);emit(dict(stage='g13e_actual_prep_options',concepts=None if kw.get('concepts')is None else list(kw['concepts']),hippocampal_learning_override=kw.get('hippocampal_learning_override'),fast=kw.get('fast',False),actual_q=tensor(q),actual_poles=[tensor(x)for x in p],native_derived_motor=tensor(motor)));return old(q,clause_poles,*a,**kw)
 with hook(core,'_prepare_language_sequence',prep):yield

def teacher_route_guard(source,sc,events,ledger,dedup_mode,prep_options=None):
 """Strict before-writer actual capture. No response label or score input."""
 try:
  view,rec=repeated_view(source,sc);
  if prep_options is not None:
   require(len(prep_options)==1 and prep_options[0]['hippocampal_learning_override'] is False,'actual native spiking-only query path, no hippocampal learning');z=prep_options[0];physical=[r for r in events if r['stage']=='physical'and r['prep']];require([r['input']['sha256']for r in physical]==[r['sha256']for r in z['actual_poles']]+[z['native_derived_motor']['sha256']]and z['actual_q']['sha256']==z['actual_poles'][0]['sha256'],'exact actual forwarded pole order and native derived motor physical package');
  require(rec is not None,'actual source BPE repeated exact');require(any(x['stage']=='chronology_canonical'and x['exact']for x in sc),'actual literal source canonicalization');q=[x for x in sc if x['stage']=='chronology_clause_cleanup'and x['ordinal']in(0,1)];require(len(q)==2 and [x['ordinal']for x in q]==[0,1] and all(x['object_authority']and x['protected']['overall']for x in q),'actual two full typed native event cleanup objects');keys=[canonical(v)for v in source['ordered_events']];require(all(ledger.authority(x['row'],keys[x['ordinal']])for x in q),'actual cleanup singleton observed event rows');require(q[0]['row']!=q[1]['row'],'distinct actual event rows');p=dict(events=events);j=ledger_route_join(source,sc,p,ledger);selected=[r for r in events if r['stage']=='selected_query'];prep_actual=[r for r in events if r['stage']=='preparation'];require(len(selected)==len(prep_actual)==1,'actual native selected query and preparation telemetry');ss=selected[0];pp=prep_actual[0];row_to_sha={x['row']:x['selected']['sha256']for x in q};ssha=[x['sha256']for x in ss['poles']];psha=[x['sha256']for x in pp['poles']];require(len(ss['indices'])==len(ssha)and len(set(ss['indices']))==len(ssha)and all(row_to_sha.get(i)==v for i,v in zip(ss['indices'],ssha)),'actual selected native query only witnessed source event rows');require(ss['q']['sha256']==ssha[0]and pp['q']['sha256']==psha[0],'actual native selected/prepared first pole exact')
  if dedup_mode=='stock':
   # True native stock comparison deliberately can erase second event. Keep
   # actual source cleanup/witness authority, never pretend matched physical dose.
   require(len(ssha)in(1,2)and psha==ssha,'actual true native stock forwards only one/two witnessed event poles');
   if prep_options is not None:require([x['sha256']for x in prep_options[0]['actual_poles']]==ssha,'actual stock forwarded subset exact');
   return dict(qualified=True,source_ledger_route=j,physical_order='native_stock',repeat_exact_bpe=rec,typed_cleanup=True)
  require(j['qualified'] and j['typed_source_evidence'],'actual fully typed source-selected physical route');sel=[r for r in sc if r['stage']=='chronology_selected'];require(len(sel)==1 and ss['indices']==sel[0]['rows']and ssha==[x['sha256']for x in sel[0]['selected']],'actual native selected row/vector metadata matches live source objects');forwarded=ssha[::-1]if dedup_mode=='order_sham'else ssha;require(psha==forwarded,'actual prepared pole order exactly matches source selection or reverse sham');
  if prep_options is not None:require([x['sha256']for x in prep_options[0]['actual_poles']]==forwarded,'actual forwarded pole hashes exact');
  prep=[x for x in sc if x['stage']=='chronology_prepared'];d=[x for x in sc if x['stage']=='chronology_decoder'];expect=[1,0]if dedup_mode=='order_sham'else[0,1];require(len(prep)==len(d)==1 and prep[0]['qualified']and prep[0]['order']==expect and not d[0]['modified'],'actual native physical order and unmodified decoder sum');return dict(qualified=True,source_ledger_route=j,physical_order=expect,repeat_exact_bpe=rec,typed_cleanup=True,decoder_sum_sha=d[0]['native']['sha256'])
 except(RuntimeError,KeyError,ValueError,TypeError,IndexError)as e:raise RouteRefused(str(e))
