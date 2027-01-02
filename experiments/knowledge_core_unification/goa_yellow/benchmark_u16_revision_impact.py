"""Independent authored exact snapshot-pair transfer (no modified source)."""
import argparse,json,time
from dataclasses import replace
from .benchmark_u16_context_transfer import load_reference,collect_reference
from .benchmark_observed_revision_impact import independent,CAPS,METHODS
from .hkb_direct import bind_hkb_read
from .canonical_map_admission import issue_canonical_map_lease,CanonicalAdmissionBudget
from .observed_conjunctive import PatternVariable,PatternAtom,PatternIntent
from .observed_revision_impact import ImpactDemand,compare_admitted_revision
from .test_observed_revision_impact import repin


def run(root,manifest):
 c,t,bench,worlds,pins=load_reference(root,manifest);b=bind_hkb_read(c.read);maps,inv,visible,audit,vocab=collect_reference(c,t,bench);bases={'chess':t.W,'geometry':visible,'audit':audit};results=[];owner='caller';admitted={};unavailable=[]
 def lease(w):
  if w.version not in admitted:
   x=issue_canonical_map_lease(b,w,owner=owner,generation=w.version,limits=CanonicalAdmissionBudget());assert x.status=='issued',x.reason;admitted[w.version]=x
  return admitted[w.version]
 for entry in maps.values():
  new=entry['world'];old=bases[entry['family']]
  if new.version==old.version:continue
  a,e=lease(old),lease(new)
  for scope in old.scope_versions:
   if scope not in new.scope_versions:unavailable.append((entry['family'],entry['labels'],scope));continue
   if entry['family']=='chess':
    ds=tuple(tuple(x for x,k in old.entities.items() if k==kind) for kind in ('роль','предмет','материал'))
    variables=tuple(PatternVariable('x'+str(i),kind,x) for i,(kind,x) in enumerate(zip(('роль','предмет','материал'),ds)));atoms=(PatternAtom('x0','замена','x1'),PatternAtom('x1','состав','x2'),PatternAtom('x0','материал_фигуры','x2'))
   else:
    ds=tuple(vocab[scope]);variables=tuple(PatternVariable('x'+str(i),'node',ds) for i in range(3));atoms=(PatternAtom('x0','a','x1'),PatternAtom('x1','b','x2'),PatternAtom('x0','h','x2'))
   p=PatternIntent(owner,old.version,scope,old.scope_versions[scope],variables,atoms);q=repin(p,new)
   ds=(ImpactDemand(p,q),ImpactDemand(p,q,tuple(v.subjects[0] for v in p.variables)))
   want,wi=independent(old,new,ds);row=dict(family=entry['family'],labels=entry['labels'],scope=scope,old=old.version,new=new.version,changed_slots=len(want),owner_admission_work=a.work_units+e.work_units,methods={})
   for m in METHODS:
    arm=[]
    for cap in CAPS:
     x=compare_admitted_revision(b,old,new,a.lease,e.lease,ds,budget=cap,method=m);assert x.work_units<=cap
     if x.status=='qualified_impact':
      assert {(x0.context,x0.subject,x0.role):(x0.removed,x0.added,x0.modified,x0.source_changed) for x0 in x.deltas}==want;assert tuple(y.changed_slots for y in x.demands)==wi
     else:assert x.status=='deferred' and not x.demands and not x.deltas,x.reason
     arm.append(dict(cap=cap,status=x.status,work=x.work_units,lookups=x.lookup_count,owner_records=x.compared_owner_records,rows=x.inspected_rows))
    row['methods'][m]=arm
   results.append(row)
 return dict(source_pins=pins,authored_maps=len(maps),paired_panels=results,absent_after_scopes=unavailable,unique_admitted=len(admitted),total_unique_admission_work=sum(x.work_units for x in admitted.values()))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);a=p.parse_args();out=run(a.root,a.manifest);open(a.output,'w').write(json.dumps(out,ensure_ascii=False,indent=2));print('panels',len(out['paired_panels']),'absent',len(out['absent_after_scopes']))
