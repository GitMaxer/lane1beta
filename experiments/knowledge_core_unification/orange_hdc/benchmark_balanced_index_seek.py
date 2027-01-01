import json,sys,time,random,statistics
from pathlib import Path
from fast_compact_tdr import E
from compact_palette_credit import load_compact
from indexed_phase_archive import load_index,seek
from native_flat_scope import require
def run(palette,manifest,archive_manifest,assets,work):
 m=json.loads(manifest.read_text());a=json.loads(archive_manifest.read_text());e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=m['seed']);t=time.perf_counter();p=load_compact(palette,e,m['archive_sha']);palette_s=time.perf_counter()-t
 pins=tuple(a['phase_pins']);idx={};rows=[]
 for z in a['rows']:
    k=z['stride'];t=time.perf_counter();q=load_index(work/f'orange-hdc216-stride{k}.index',z['archive_sha'],a['source_sha'],a['original_ledger_sha'],p.full_W_sha,pins);op=time.perf_counter()-t
    idx[k]=q;rows.append(dict(stride=k,archive_bytes=z['archive_bytes'],open_s=op,seeks=[]))
 table={r['stride']:r for r in rows};ks=sorted(idx);order=list(range(len(pins)));random.Random(21701).shuffle(order)
 for rep,i in enumerate(order):
    for k in ks[rep%len(ks):]+ks[:rep%len(ks)]:
      t=time.perf_counter();c,v,n=seek(p.base,idx[k],i);dt=time.perf_counter()-t;require(n==i%k+1,'exact predeclared decoded frame count');table[k]['seeks'].append(dict(index=i,decoded_frames=n,s=dt,exact=True))
 return dict(status='complete',source_sha=a['source_sha'],original_ledger_sha=a['original_ledger_sha'],palette_load_s=palette_s,seek_order=order,rows=rows,no_native_return=True)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(*map(Path,sys.argv[2:])),indent=2)+'\n')
