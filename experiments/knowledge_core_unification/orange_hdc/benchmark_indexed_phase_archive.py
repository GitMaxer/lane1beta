import json,sys,time,hashlib
from pathlib import Path
import torch
from fast_compact_tdr import E
from compact_palette_credit import load_compact
from native_flat_scope import require,t_sha
from sparse_credit_ledger import full_digest
from audit_independent_sparse_credit import sparse
from indexed_phase_archive import empty,encode,load_index,seek,verify_all
from native_credit_ledger import write_new,digest
def run(actual,palette,manifest,ledger_manifest,assets,work):
 raw=actual.read_bytes();x=json.loads(raw);m=json.loads(manifest.read_text());lm=json.loads(ledger_manifest.read_text());require(x['status']=='complete'and x['root_restored']and digest(raw)==lm['source_sha'],'exact complete actual archive source')
 e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=m['seed']);p=load_compact(palette,e,m['archive_sha']);base=p.base;c,v=empty();a=x['B_arms']['source_synaptic_bank']
 c,v,n,peak=sparse(base,c,v,x['A_lessons']);require(full_digest(base,c,v)==a['base_W'],'actual common A W exact');snapshots=[(c.clone(),v.clone())];pins=[a['base_W']]
 for lesson in a['lessons']:
    c,v,z,pk=sparse(base,c,v,[lesson]);n+=z;peak=max(peak,pk);h=full_digest(base,c,v);require(h==lesson['bank_write']['after_W'],'actual original native per-lesson W exact');snapshots.append((c.clone(),v.clone()));pins.append(h)
 require(n==67 and len(snapshots)==13 and pins[-1]==lm['B3_sha'],'exact original full private lesson history');rows=[]
 for stride in(1,4,8,13):
    t=time.perf_counter();data,frames=encode(base,snapshots,lm['source_sha'],lm['archive_sha'],p.full_W_sha,pins,stride);enc=time.perf_counter()-t;h=digest(data);path=work/f'orange-hdc216-stride{stride}.index';write_new(path,data);t=time.perf_counter();idx=load_index(path,h,lm['source_sha'],lm['archive_sha'],p.full_W_sha,pins);op=time.perf_counter()-t
    t=time.perf_counter();allz=verify_all(base,idx);verify_s=time.perf_counter()-t;require(all(torch.equal(c,k)and torch.equal(v.view(torch.int32),w.view(torch.int32))for (c,v),(k,w)in zip(snapshots,allz)),'exact all actual native lesson snapshots')
    seeks=[]
    for i in(0,4,8,12):
      t=time.perf_counter();c,v,nf=seek(base,idx,i);elapsed=time.perf_counter()-t;require(torch.equal(c,snapshots[i][0])and torch.equal(v.view(torch.int32),snapshots[i][1].view(torch.int32)),'actual indexed random access exact');seeks.append(dict(index=i,decoded_frames=nf,s=elapsed))
    rows.append(dict(stride=stride,archive_sha=h,archive_bytes=len(data),encode_s=enc,open_s=op,all_verify_s=verify_s,frames=frames,seeks=seeks))
 return dict(status='complete',source_sha=lm['source_sha'],original_ledger_sha=lm['archive_sha'],phase_pins=pins,dense_thirteen_bytes=13*516*50257*4,actual_scored_updates=n,peak_columns=peak,rows=rows,no_native_return=True)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(*map(Path,sys.argv[2:])),indent=2)+'\n')
