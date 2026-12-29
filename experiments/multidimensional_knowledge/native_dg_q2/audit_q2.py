"""Independent streaming native Q2 receipt audit. No native runtime execution."""
import argparse,base64,gzip,hashlib,itertools,json,collections
from pathlib import Path
import numpy as np
def sha(x):return hashlib.sha256(x).hexdigest()
def decode(x):
 b=base64.b64decode(x['b64'],validate=True);assert sha(b)==x['sha256'];a=np.frombuffer(b,dtype=np.float32).reshape(x['shape'])
 assert x['dtype']=='torch.float32' and np.all(np.isfinite(a));return a.ravel()
def digest_path(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def cos(a,b):return float(a@b/max(1e-12,float(np.linalg.norm(a)*np.linalg.norm(b))))
def run(raw,summary):
 s=json.loads(summary.read_text());assert digest_path(raw)==s['raw_sha256'];expected={(m['seed'],m['device'],m['mode']):m for m in s['modes']}
 total=collections.Counter();cpu={};current=None;counts={};clean={};geo={};pair=[0,0.,0];modes=[];last=None
 decoded=rankchecks=projectionchecks=0;rows=0;max_geom_delta=0.;peak=0
 with gzip.open(raw,'rt')as f:
  for l in f:
   r=json.loads(l);rows+=1;st=r['stage'];total[st]+=1;last=r
   if 'seed'in r:
    k=(r['seed'],r['device'],r['mode'])
    if k!=current:
     assert current is None or prev=='mode_terminal';current=k;counts=collections.defaultdict(lambda:[0]*7);clean={};geo=collections.defaultdict(list);pair=[0,0.,0]
   prev=st
   if st=='fit':
    for name in ('table','negative'):
     assert sha(json.dumps({int(i):v for i,v in r[name].items()},sort_keys=True,separators=(',',':'),allow_nan=False).encode())==r[name+'_sha']
   if 'actual' in r:
    a=r['actual'];v={name:decode(a[name])for name in ('raw','actual_grid','reconstructed_preprojection','ec','drive','projection')};decoded+=6
    assert np.count_nonzero(v['raw'])==5;ids=np.argsort(-v['drive'],kind='stable')
    assert set(ids[:5])==set(a['dg']);assert abs(float(v['drive'][ids[4]]-v['drive'][ids[5]])-a['margin5_6'])<=1e-7;rankchecks+=1
    if r['mode']=='a000':assert np.array_equal(v['ec'],v['actual_grid'])
    if r['mode'] not in ('raw_unscaled',):assert abs(np.linalg.norm(v['ec'])-np.linalg.norm(v['actual_grid']))<2e-5
    ck=(r['seed'],r['mode'],st,r['id'],r.get('kind',''))
    if r['device']=='cpu':cpu[ck]=(tuple(a['dg']),v['projection'].copy(),a['margin5_6'])
    else:
     x,p,m=cpu.pop(ck);eq=tuple(a['dg'])==x;d=float(np.max(np.abs(v['projection']-p)))
     assert a['paired_cpu']['dg_equal']==eq and abs(a['paired_cpu']['projection_max_abs']-d)<1e-8 and a['paired_cpu']['cpu_margin5_6']==m
     pair[0]+=int(eq);pair[1]=max(pair[1],d);pair[2]+=1
    if st=='eval_clean':clean[r['id']]=(v['ec'].copy(),v['drive'].copy(),v['projection'].copy(),tuple(a['dg']))
    if st=='eval':
     ce,cd,cp,target=clean[r['id']];assert tuple(r['actual_clean_dg'])==target
     pp=decode(r['corrected_counterfactual_native_projection']);decoded+=1;projectionchecks+=1
     assert abs(float(np.linalg.norm(v['projection']-cp))-r['direct_projection_l2'])<=1e-6
     assert abs(float(np.linalg.norm(pp-cp))-r['corrected_projection_l2'])<=1e-6
     if tuple(r['corrected_dg'])==target:assert np.array_equal(pp,cp)
     if r['group']=='held':geo['held_'+r['kind']].append([cos(v['ec'],ce),cos(v['drive'],cd),len(set(a['dg'])&set(target)),a['margin5_6']])
     for label,pred in [('direct',a['dg']),('corrected',r['corrected_dg']),('shuffled',r['shuffled_dg'])]:
      ident=r[label+'_identity'];hit=ident['winner']==r['id'];accept=ident['accept'];eq=tuple(pred)==target;g=r['group'];ct=counts['|'.join((g,r['kind'],label))]
      ct[0]+=1;ct[1]+=int(eq);ct[2]+=len(set(pred)&set(target));ct[3]+=int(hit);ct[4]+=int(accept and hit);ct[5]+=int(accept and g=='held');ct[6]+=int(eq and g=='held' and not accept)
   if st=='mode_terminal':
    assert r==expected[current] and r['component_exact'] and r['counts']==dict(counts)
    for (i,(ce,cd,cp,cs)),(j,(de,dd,dp,ds)) in itertools.combinations(clean.items(),2):
     ii=i.split(':');jj=j.split(':');typ='same_A'if ii[0]==jj[0]else 'same_B'if ii[1]==jj[1]else 'opposite'
     geo[typ].append([cos(ce,de),cos(cd,dd),len(set(cs)&set(ds))])
    assert len(geo)==len(r['geometry_means'])
    for name,z in geo.items():
     g=r['geometry_means'][name];assert len(z)==g['n']
     d=float(np.max(np.abs(np.asarray(z).mean(0)-g['mean'])));max_geom_delta=max(max_geom_delta,d);assert d<1e-6,(current,name,d)
    if r['device']=='cuda':
     p=r['paired_cpu_summary'];assert pair[0]==p['dg_equal'] and pair[2]==p['rows'] and abs(pair[1]-p['max_projection_abs'])<1e-8
    modes.append({'seed':r['seed'],'device':r['device'],'mode':r['mode'],'pair':pair,'gate':r['detached_signal_gate'],'component_exact':r['component_exact']})
 assert last['status']=='PASS' and last['mode_count']==len(modes)==140 and last['rows_before_terminal']==rows-1 and not cpu
 return {'raw_sha256':s['raw_sha256'],'rows':rows,'stages':dict(total),'actual_response_receipts':rankchecks,'decoded_tensor_sha_verified':decoded,'projection_checks':projectionchecks,
   'mode_terminals':len(modes),'gpu_paired_dg_equal':sum(m['pair'][0]for m in modes),'gpu_paired_rows':sum(m['pair'][2]for m in modes),'max_pair_projection_abs':max(m['pair'][1]for m in modes),
   'max_geometry_rederive_delta':max_geom_delta,'all_component_exact':all(m['component_exact']for m in modes),'science_gates':dict(collections.Counter(m['gate']for m in modes)),'terminal':last}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('summary',type=Path);a=p.parse_args();print(json.dumps(run(a.raw,a.summary),sort_keys=True,indent=2))
