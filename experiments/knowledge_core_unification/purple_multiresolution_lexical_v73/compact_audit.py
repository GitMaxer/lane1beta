"""Exact compact transport qualification + bounded component benchmark."""
import argparse,collections,hashlib,json,statistics,time,tracemalloc
from pathlib import Path
from dataclasses import replace
from sidecar import *
import compact
from run import load,row_object,refused,native_encode


def audit(codec,datasets):
    out={};allcases=[]
    for key,rows in datasets.items():
        c=collections.Counter();dense=[];small=[]
        for row in rows:
            side=row_object(codec,row);ticket=side.ticket_fixture();b=compact.pack(side);a=side.packet()
            restored=compact.restore(codec,b,ticket);require(restored.packet()==a and restored.ids==side.ids and restored.original==side.original,'exact canonical packet from compact')
            c['compact_roundtrip_exact']+=1;dense.append(len(a));small.append(len(b));allcases.append((row,a,b,ticket))
            bad=bytearray(b);bad[-33]^=1;refused(lambda:compact.restore(codec,bytes(bad),ticket));c['compact_corrupt_refused']+=1
            refused(lambda:compact.restore(codec,b,replace(ticket,scope='foreign')));c['compact_foreign_refused']+=1
            refused(lambda:compact.restore(codec,b,replace(ticket,packet_pin='0'*64)));c['compact_foreign_refused']+=1
            for mutate in ('codec','policy','scope','trailing'):
                x=bytearray(b[:-32]);p=len(compact.MAGIC)+2
                if mutate=='codec':x[p]^=1
                elif mutate=='policy':x[p+32]^=1
                elif mutate=='scope':x[p+64+4]^=1
                else:x.extend(b'\x00')
                bad=bytes(x)+hashlib.sha256(x).digest();refused(lambda:compact.restore(codec,bad,ticket));c['compact_rehashed_mutation_refused']+=1
        size=lambda x:dict(min=min(x),median=statistics.median(x),max=max(x),total=sum(x))
        out[key]={'counts':dict(c),'sizes':{'canonical':size(dense),'compact':size(small)}}
    # No-original and same-byte different segmentation cases also retain exact
    # canonical digest in compact mode, including restored typography edges.
    raw='  name  '.encode();ids=native_encode(raw.decode(),'flat_prefix')
    p=Sidecar(codec,ids,None,'presented_only','only');q=Sidecar(codec,ids,raw,'flat_prefix','known')
    require(compact.restore(codec,compact.pack(p),p.ticket_fixture()).original is None,'unavailable original invented')
    require(compact.restore(codec,compact.pack(q),q.ticket_fixture()).original==raw,'edge whitespace lost')
    out['special']={'presented_only_exact':True,'typography_edges_exact':True}
    return out,allcases


def bench(codec,cases):
    # Use all fixed actual + held rows. Precomputed codec and raw input/witness
    # (like a receiving ingress) shared. Three warm-ups, seven repetitions.
    times={k:[]for k in ('build_canonical','build_and_pack_compact','restore_canonical','restore_compact')}
    for i in range(10):
        names=list(times);names=names[i%len(names):]+names[:i%len(names)]
        for mode in names:
            t=time.perf_counter_ns();n=0
            for row,a,b,ticket in cases:
                if mode=='build_canonical':value=row_object(codec,row).packet();require(value==a,'canonical timing parity')
                elif mode=='build_and_pack_compact':value=compact.pack(row_object(codec,row));require(value==b,'compact timing parity')
                elif mode=='restore_canonical':value=Sidecar.restore(codec,a,ticket).packet();require(value==a,'restore timing parity')
                else:value=compact.restore(codec,b,ticket).packet();require(value==a,'compact restore timing parity')
                n+=len(value)
            if i>=3:times[mode].append((time.perf_counter_ns()-t)/1e9)
    # Maximum 4096 token synthetic ASCII source, one long lexical unit; no
    # claim true corpus max RSS or native runtime memory. Trace Python heap only.
    tid=next(i for i,b in enumerate(codec._bytes)if b==b'a');row=('maximum-tokens',[tid]*MAX_TOKENS,b'a'*MAX_TOKENS,'exact','none',None)
    peaks={}
    for kind in ('build','compact_restore'):
        x=row_object(codec,row);packed=compact.pack(x);ticket=x.ticket_fixture()
        tracemalloc.start()
        if kind=='build':y=row_object(codec,row)
        else:y=compact.restore(codec,packed,ticket)
        _,peak=tracemalloc.get_traced_memory();tracemalloc.stop();peaks[kind]=peak
        require(y.ids==x.ids,'max extent exact')
    return {'scope':'descriptive standalone source build/serialization/restore (shared codec already initialized); no native runtime timing; compact is transport not resident-state savings',
            'warmups_per_arm':3,'repetitions_per_arm':7,'cases_per_rep':len(cases),
            'seconds':{k:dict(all=v,min=min(v),median=statistics.median(v),max=max(v))for k,v in times.items()},
            'bounded_stress':{'tokens':MAX_TOKENS,'bytes':MAX_TOKENS,'scalar_spans':MAX_TOKENS,'grapheme_spans':MAX_TOKENS,'lexemes':1,
                'canonical_packet_bytes':len(x.packet()),'compact_packet_bytes':len(packed),'tracemalloc_python_peak_bytes':peaks,
                'scope':'synthetic fixed ASCII 4096-token row; Python tracked allocations only, no full RSS'}}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('ca3',type=Path);p.add_argument('history',type=Path);p.add_argument('assets',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--bench',type=Path)
    a=p.parse_args();codec,data=load(a.ca3,a.history,a.assets);r,cases=audit(codec,data);a.out.write_text(json.dumps(r,sort_keys=True,indent=2)+'\n')
    if a.bench:a.bench.write_text(json.dumps(bench(codec,cases),sort_keys=True,indent=2)+'\n')
