"""Non-overlap actual Flat physical tick ledger, only atomically sealed receipts."""
import argparse,json
from pathlib import Path
try:
 from .split_evidence import available,load
except ImportError:
 from split_evidence import available,load
def ledger(root):
 rows=[]
 def add(name,path,keys):
  x=load(root,path)
  for k in keys:x=x[k]
  assert type(x)is int and x>=0
  rows.append(dict(experiment=name,receipt=path,physical_ticks=x))
 add('cycle-start common prospective birth','common-cohort.json',('total_current_physical_ticks',))
 add('separate historical matched source control','common-cohort.json',('historical_matched_control_ticks',))
 add('fresh prospective recovery incl birth','fresh-recovery-cohort.json',('total_ticks',))
 add('exposed fallback requalification12047','exposed-fallback-12047.json',('physical_ticks',))
 add('exposed current sparse local PA replay','exposed-pa-12047.json',('result','physical_ticks'))
 add('exposed new-state continuation incl exact measured birth','continuation-newstate-12607.json',('physical_ticks_including_birth',))
 add('exposed HKB direct native bridge12047','hkb-native-12047.json',('physical_ticks',))
 add('historical second-owner read-only requalification11867','second-owner-historical-11867.json',('physical_ticks',))
 add('detached current second-owner requalification11867','second-owner-current-11867.json',('physical_ticks',))
 add('all six fixed32 fresh source-paired arms','prospective32-final.json',('physical_ticks',))
 add('fresh12623 exact requalification before HKB','fresh-hkb-hmt12-fallback-12623.requalification.json',('qualification_ticks',))
 add('fresh12623 direct HKB actual native bridge','fresh-hkb-hmt12-fallback-12623.json',('physical_ticks',))
 for name,path in [('fresh12623 composed native bridge','composed-native-hmt12-fallback-12623.json'),('fresh12623 separate alternative native probes','alternative-native-hmt12-fallback-12623.json')]:
  if available(root,path):add(name,path,('physical_ticks',))
 if available(root,'refit-negative-native-12623.json'):add('fresh12623 explicit source-refit negative-control','refit-negative-native-12623.json',('physical_ticks',))
 for seed in (12641,12643,12647):
  for arm in ('fixed32','fit-stop'):
   for name,path,field in [(f'fit-policy {seed}/{arm} exact requalification',f'fitstop-hkb-{arm}-{seed}.requalification.json','qualification_ticks'),(f'fit-policy {seed}/{arm} direct HKB',f'fitstop-hkb-{arm}-{seed}.json','physical_ticks'),(f'fit-policy {seed}/{arm} composed native',f'fitstop-composed-{arm}-{seed}.json','physical_ticks'),(f'fit-policy {seed}/{arm} current common requalification',f'latest-common-{arm}-{seed}.json','physical_ticks')]:
    if available(root,path):add(name,path,(field,))
 if available(root,'latest-common-hmt12-fallback-12623.json'):add('fresh12623 current common requalification','latest-common-hmt12-fallback-12623.json',('physical_ticks',))
 if available(root,'fitstop-final.json'):add('all fit-only stopping cohort arms','fitstop-final.json',('physical_ticks',))
 else:
  for seed in (12641,12643,12647):
   for arm in ('fixed32','fit-stop'):
    path=f'fitstop-{arm}-{seed}.json'
    if available(root,path):add(f'sealed fit-only stopping arm {seed}/{arm}',path,('physical_ticks',))
 for seed in (12701,12703,12707):
  path=f'spectral-birth-{seed}.json'
  if available(root,path):add(f'fresh triadic source qualification {seed}',path,('physical_ticks',))
  path=f'spectral-postseal-{seed}.json'
  if available(root,path):add(f'exposed triadic postseal physical margin diagnostic {seed}',path,('physical_ticks',))
  for classes in (3,):
   path=f'spectral-native-{classes}-{seed}.json'
   q=f'spectral-native-{classes}-{seed}.requalification.json'
   if available(root,q):add(f'triadic native exact source requal {seed}',q,('qualification_ticks',))
   if available(root,path):add(f'broad triadic native sealed {seed}',path,('physical_ticks',))
 for name,path,field in [('broad binary exact source requal12643','spectral-native-2-12643.requalification.json','qualification_ticks'),('broad binary native sealed12643','spectral-native-2-12643.json','physical_ticks'),('latest common direct HKB replay12623','current-hkb-replay-12623.json','physical_ticks')]:
  if available(root,path):add(name,path,(field,))
 for path,field in [('spectral-native-2-12647.requalification.json','qualification_ticks'),('spectral-native-2-12647.json','physical_ticks')]:
  if available(root,path):add('independent repeated broader binary source12647 '+field,path,(field,))
 # Phase receipts are cumulative; count newest only if no final result.
 for classes,seeds in [(2,(12643,12647)),(3,(12701,12703,12707))]:
  for seed in seeds:
   final=f'spectral-native-{classes}-{seed}.json'
   if not available(root,final):
    for phase in ('final','acquire','initial'):
     path=f'spectral-native-{classes}-{seed}.{phase}.json'
     if available(root,path):
      add(f'broad spectral native sealed cumulative phase {classes}/{seed}/{phase}, incomplete',path,('physical_ticks',));break
 for seed in (12901,12903):
  for arm in ('grouped-original','balanced-original','balanced-diverse'):
   path=f'spectral-balanced-{arm}-{seed}.json'
   if available(root,path):add(f'fresh triadic matched calendar {seed}/{arm}',path,('physical_ticks',))
 if available(root,'local-margin-preflight.json'):add('fresh stock one-wave margin instrumentation parity preflight','local-margin-preflight.json',('physical_ticks',))
 for seed in (13001,13003):
  for arm in ('stock','margin','sham'):
   path=f'local-margin-{arm}-{seed}.json'
   if available(root,path):add(f'fresh conditional local margin source {seed}/{arm}',path,('physical_ticks',))
 if available(root,'full-window-joint-preflight.json'):add('fresh full-window joint preflight complete physical arms','full-window-joint-preflight.json',('physical_ticks',))
 for seed in (13111,13113):
  for arm in ('full-stock','recovery','sham'):
   path=f'full-window-joint-{arm}-{seed}.json'
   if available(root,path):add(f'fresh joint full-window source {seed}/{arm}',path,('physical_ticks',))
 for seed in (13201,13203,13207):
  for arm in ('default30','full12','full30'):
   path=f'full-window-portability-{arm}-{seed}.json'
   if available(root,path):add(f'fresh full-window-only source portability {seed}/{arm}',path,('physical_ticks',))
 for seed in (13301,13303):
  for arm in ('original-repeat','original-diverse','permuted-repeat','permuted-diverse'):
   path=f'spectral-permutation-{arm}-{seed}.json'
   if available(root,path):add(f'fresh factorial native source permutation {seed}/{arm}',path,('physical_ticks',))
 for prefix,seeds,arms in [('spectral-portability-triadic',(13201,13203,13207),('default30','full12','full30')),('spectral-permutation-triadic',(13301,13303),('original-repeat','original-diverse','permuted-repeat','permuted-diverse'))]:
  for seed in seeds:
   for arm in arms:
    stem=f'{prefix}-{arm}-{seed}';path=stem+'.requalification.json'
    if available(root,path):add(stem+' exact source requal',path,('qualification_ticks',))
    final=stem+'.json'
    if available(root,final):add(stem+' sealed final transfer',final,('physical_ticks',))
    else:
     for phase in ('final','acquire','initial'):
      path=stem+'.'+phase+'.json'
      if available(root,path):add(stem+' cumulative partial '+phase,path,('physical_ticks',));break
    path=stem+'.source-negative-after.json'
    if available(root,path):add(stem+' source negative postseal',path,('physical_ticks',))
 for seed in (12801,12803,12807,12809):
  for arm in ('calendar','fit-stop'):
   path=f'calendar-stop-{arm}-{seed}.json'
   if available(root,path):add(f'fresh short calendar comparison {seed}/{arm}',path,('physical_ticks',))
 return dict(scope='sealed distinct actual Flat native physical CPU ticks only',components=rows,total_physical_ticks=sum(r['physical_ticks']for r in rows),excludes='unsealed exact-pin refusal, unit/engineering checks, detached HKB/graph/synthetic evidence and zero-tick native prototype calibration; no double counting confirmation receipts or prior replay comparisons')
def main():
 p=argparse.ArgumentParser();p.add_argument('evidence',type=Path);a=p.parse_args();print(json.dumps(ledger(a.evidence),indent=2,sort_keys=True))
if __name__=='__main__':main()
