"""Locked actual-source factor recurrence vs exhaustive/strong bound controls."""
import json,time,statistics,tracemalloc,gc,sys,collections
from pathlib import Path as FilePath
from hashlib import sha256
from panel import create,DEV,HELD,PHASES
from retrieval import prepare,resonate,certify,encode,asdict
from factor import Theta,sha
MODES=('flat','exhaustive','bound','recurrent_bound')
TRACE_IDX=(0,6,18,24)
def arm(body,reg,scope,clock,q,theta,policy,mode):
 t=time.perf_counter_ns();p=prepare(body,reg,scope,clock,q,theta,policy);prep_ns=time.perf_counter_ns()-t
 t=time.perf_counter_ns();r=resonate(p) if mode=='recurrent_bound' else None;rec_ns=time.perf_counter_ns()-t
 t=time.perf_counter_ns();d=certify(body,p,q,mode,None if r is None else r.proposal);cert_ns=time.perf_counter_ns()-t
 t=time.perf_counter_ns();raw=p.wire();dec=encode(dict(decision=asdict(d),resonator=None if r is None else asdict(r)));wire_ns=time.perf_counter_ns()-t
 metrics=dict(preflight_ns=prep_ns,recurrent_ns=rec_ns,certificate_ns=cert_ns,wire_ns=wire_ns,total_ns=prep_ns+rec_ns+cert_ns+wire_ns,proof_bytes=len(raw)+len(dec),preflight_bytes=len(raw),probes=len(p.probes),paths=len(p.paths),source_fields=len(p.fields),endpoint_evaluations=d.actual_field_reads,metric_candidates=len(d.scored),bound_skipped=len(d.certified_skipped),recurrent_work=0 if r is None else r.work)
 return p,d,r,metrics,raw

def run(seed,theta,policy,stage):
 body,samples,reg,scope,clock,descriptors,ops,w=create(seed);world=[];start_theta=theta.pin
 for pi,phase in enumerate(PHASES):
  change=None if pi==0 else ops[pi-1]();assert change is None or change.status=='source_and_memory_current';assert theta.pin==start_theta;state=body._state();rows=[];tables={'probes':{},'descriptors':{},'inputs':{},'content_fields':{}}
  for i,q in enumerate(samples):
   # Rotate arm order, each builds exact same current source preflight and
   # proof serialization independently; no amortized cache from another arm.
   modes=MODES[i%4:]+MODES[:i%4];rs={m:arm(body,reg,scope,clock,q,theta,policy,m) for m in modes}
   p,d,r,metrics,raw=rs['recurrent_bound'];assert len({sha256(x[4]).hexdigest() for x in rs.values()})==1;assert len({(x[1].status,x[1].candidate,x[1].nodes) for x in rs.values()})==1,(seed,phase,i)
   expected=q.expected
   # Revision recorded by independent fixture (context0, c-0 agent route),
   # never derive truth from a selected path after seeing model output.
   if expected is not None and pi>=1 and expected[0].endswith('ctx-0') and expected[1]=='agent' and expected[2][2].endswith('last-0'):
    expected=(expected[0],expected[1],expected[2][:-1]+(scope+'-corrected-end',))
   selected_path=next((x for x in p.paths if x.id==d.candidate),None)
   full_selected=None if selected_path is None else (selected_path.context,selected_path.role,selected_path.nodes)
   nominal_correct=full_selected is not None and full_selected==expected
   false=d.candidate is not None and (expected is None or not nominal_correct)
   rec_match=r.proposal is not None and r.proposal==d.candidate;rec_false=r.proposal is not None and r.proposal!=d.candidate
   traces={}
   if i in TRACE_IDX:
    for m in MODES:
     gc.collect();tracemalloc.start();a,*_=arm(body,reg,scope,clock,q,theta,policy,m);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();traces[m]=peak
   # Transparent exact evidence dedup with SHA references, no opaque archives.
   x=json.loads(raw);refs={}
   for fieldname in ('probes','descriptor_receipts','input_receipts','content_fields'):
    key={'probes':'probes','descriptor_receipts':'descriptors','input_receipts':'inputs','content_fields':'content_fields'}[fieldname];refs[fieldname]=[]
    for z in x.pop(fieldname):
     h=sha256(encode(z)).hexdigest();tables[key][h]=z;refs[fieldname].append(h)
   reconstructed=dict(x)
   for fieldname,ids in refs.items():key={'probes':'probes','descriptor_receipts':'descriptors','input_receipts':'inputs','content_fields':'content_fields'}[fieldname];reconstructed[fieldname]=[tables[key][h] for h in ids]
   assert encode(reconstructed)==raw
   rows.append(dict(index=i,kind=q.kind,nominal_expected=expected,nominal_correct=nominal_correct,false=false,preflight=x,preflight_refs=refs,preflight_sha=sha256(raw).hexdigest(),marker_fields=[v.rows for v in q.marker_fields],marker_keys=q.marker_keys,decisions={m:asdict(v[1]) for m,v in rs.items()},resonator=asdict(r),recurrent_matches_exact=rec_match,recurrent_unsafe_if_uncertified=rec_false,metrics={m:v[3] for m,v in rs.items()},traced_peak=traces))
  body._source_ready();assert body._state()==state;entry=dict(seed=seed,width=w,phase=phase,state=state,theta_sha=theta.pin,source_change=None if change is None else asdict(change),rows=rows,tables=tables)
  # Transparent data per held phase; each table chunk and query chunk ≤500KB.
  scope_header={k:v for k,v in entry.items() if k not in ('rows','tables')};table_refs={}
  for key,table in tables.items():
   payload=encode(scope_header|dict(table=key,rows=table));assert len(payload)<=500000,(key,len(payload));name=f'{stage}-{seed}-{phase}-{key}.json';FilePath(name).write_bytes(payload);table_refs[key]=dict(file=name,sha=sha256(payload).hexdigest())
  # Split query rows into bounded chunks while preserving order and table refs.
  parts=[];chunk=[]
  for row in rows:
   test=encode(scope_header|dict(table_refs=table_refs,rows=chunk+[row]))
   if len(test)>500000 and chunk:parts.append(chunk);chunk=[row]
   else:chunk.append(row)
  if chunk:parts.append(chunk)
  for j,part in enumerate(parts):
   rawpart=encode(scope_header|dict(table_refs=table_refs,rows=part));assert len(rawpart)<=500000;FilePath(f'{stage}-{seed}-{phase}-queries-{j}.json').write_bytes(rawpart)
  world.append(entry);print(seed,w,phase,'queries',len(rows),'exact selected',sum(x['decisions']['flat']['candidate'] is not None for x in rows),'false',sum(x['false'] for x in rows),'recurrent unsafe unc ert',sum(x['recurrent_unsafe_if_uncertified'] for x in rows),flush=True)
 return world

def summarize(data):
 rows=[r for w in data for ph in w for r in ph['rows']];out={}
 for phase in PHASES:
  rr=[r for w in data for ph in w if ph['phase']==phase for r in ph['rows']];metrics={}
  for m in MODES:
   metrics[m]={k:sum(r['metrics'][m][k] for r in rr) for k in ('probes','paths','source_fields','endpoint_evaluations','metric_candidates','bound_skipped','recurrent_work','proof_bytes')};metrics[m]['median_total_ms']=statistics.median(r['metrics'][m]['total_ns']/1e6 for r in rr);metrics[m]['median_preflight_ms']=statistics.median(r['metrics'][m]['preflight_ns']/1e6 for r in rr);metrics[m]['median_certificate_ms']=statistics.median(r['metrics'][m]['certificate_ns']/1e6 for r in rr);metrics[m]['median_recurrent_ms']=statistics.median(r['metrics'][m]['recurrent_ns']/1e6 for r in rr);metrics[m]['median_traced_peak']=statistics.median(r['traced_peak'][m] for r in rr if r['traced_peak'])
  out[phase]=dict(rows=len(rr),known_nominal=sum(r['kind']=='known_path' for r in rr),selected=sum(r['decisions']['flat']['candidate'] is not None for r in rr),nominal_correct=sum(r['nominal_correct'] for r in rr),false=sum(r['false'] for r in rr),statuses=dict(collections.Counter(r['decisions']['flat']['status'] for r in rr)),recurrent_status=dict(collections.Counter(r['resonator']['status'] for r in rr)),recurrent_match=sum(r['recurrent_matches_exact'] for r in rr),recurrent_unsafe=sum(r['recurrent_unsafe_if_uncertified'] for r in rr),metrics=metrics)
 return out
if __name__=='__main__':
 stage=sys.argv[1];cohort=DEV if stage=='dev' else HELD if stage=='held' else None;assert cohort is not None
 if stage=='held':
  for line in FilePath('CODE_SHA256').read_text().splitlines():h,f=line.split();assert sha256(FilePath(f).read_bytes()).hexdigest()==h
 source=json.loads(FilePath('../purple-hkb-factor-access-jan01/policy.json').read_bytes());l=source['locked'];assert sha(l)==source['sha256'];theta=Theta(**l['theta']);assert theta.pin==l['theta_sha'];policy=l['policies']['learned'];data=[]
 for seed in cohort:data.append(run(seed,theta,policy,stage))
 FilePath(stage+'-summary.json').write_text(json.dumps(summarize(data),indent=2,sort_keys=True));print(json.dumps(summarize(data),indent=2),flush=True)
