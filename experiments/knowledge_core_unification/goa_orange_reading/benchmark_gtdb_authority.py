"""Supplemental strong explicit-identity control, not a C navigation method."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from .benchmark_gtdb_navigation import (load,load_policy,split_lineages,query_inventory,SEEDS,DEPTHS)
from .gtdb_navigation import ObservedPrefixInventory

def measure(lineages,archive_sha,gd,seed,partition,query_seed=None):
    query_seed=seed if query_seed is None else query_seed;rows=[]
    for depth in range(2,8):
        inv=ObservedPrefixInventory(lineages,depth,archive_sha);qs=query_inventory(lineages,depth,gd,query_seed,partition)
        st=time.process_time_ns();count=0
        for q in qs:
            # This path is possible only when the exact typed source-prefix
            # identity has already been supplied/verified; no cue inference.
            p=q[:depth];pin=inv.issue(p);i=inv.position(p)
            if not inv.qualify(pin,i):raise AssertionError('exact indexed identity lookup failed')
            count+=1
        rows.append(dict(depth=depth,candidates=len(inv.prefixes),queries=len(qs),exact=count,lookup_and_qualify_cpu_ms=(time.process_time_ns()-st)/1e6,
                         fingerprint_array_bytes=inv.fingerprints.nbytes,index_dict_structure_bytes=sys.getsizeof(inv._index),fingerprint_row_bytes=56,
                         index_scope_sha=inv.inventory_sha))
    return dict(seed=seed,group_depth=gd,partition=partition,query_seed=query_seed,depths=rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--archaea',type=Path,required=True);p.add_argument('--bacteria',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    load_policy();ar=load(a.archaea,'ar53');bac=load(a.bacteria,'bac120');rng=np.random.default_rng(110947);ids=rng.choice(len(bac.lineages),12000,replace=False);ext=tuple(sorted(bac.lineages[int(i)]for i in ids));rows=[];ex=[]
    for seed in SEEDS:
        for gd in DEPTHS:
            _,cal,held=split_lineages(ar.lineages,gd,seed);rows.extend([measure(cal,ar.source_sha,gd,seed,1),measure(held,ar.source_sha,gd,seed,2)])
        ex.append(measure(ext,bac.source_sha,5,seed,3,query_seed=110947))
    a.output.write_text(json.dumps(dict(scope='explicit verified literal prefix already available, exact source dictionary index + owner pin issuance/qualification; no geometry needed for this identity task. Index structure bytes only, source tuples reused; not total Python memory.',panels=rows,external=ex),indent=2)+'\n')

if __name__=='__main__':main()
