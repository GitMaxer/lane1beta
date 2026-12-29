"""Recompute compact scientific counts and source/bank receipt chain."""
import argparse,hashlib,itertools,json
from pathlib import Path

def check(ok,message):
    if not ok:raise ValueError(message)

def verify(p):
    data=json.loads(p.read_text());total=dict(seeds=0,addresses=0,index_comparisons=0,stock_aliases=0,legacy_aliases=0,orange_aliases=0,first_reads=0,held_wrapper_reads=0,exact_merges=0,unrelated_rows=0,revoked_refusals=0,unaffected_reads=0)
    check(data['status']=='complete','incomplete data')
    for s in data['panels']:
        rows=s['cases'];n=len(rows);total['seeds']+=1;total['addresses']+=n
        check(s['owner_unchanged'] and not s['release_permitted'] and s['source_only'],'scope')
        check(len({x['physical_query_sha']for x in rows})==1,'not a matched query challenge')
        check(len({x['address_sha']for x in rows})==n,'non-unique address')
        for i,r in enumerate(rows):
            check(r['orange_row']==i and r['read']==i and r['held_surface_read']==i and r['held_surface_merge']==i and r['eligible']==[i],'row transition')
            expected=hashlib.sha256(json.dumps(['orange-context-v1','world','agent',r['address']],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
            check(r['address_sha']==expected,'address pin')
            raw=r['raw'].encode();qid=hashlib.sha256(raw).hexdigest()
            check({(x['role'],x['identity'])for x in r['input_spans']}==set(map(tuple,r['address'])),'source axes')
            for x in r['input_spans']:
                check(raw[x['start']:x['end']].decode()==x['identity'] and x['query_id']==qid and len({g for _,g in x['witnesses']})>=2,'literal receipt')
            check(len({ref[0]for _,ref in r['source_proof']})>=2,'independent declared source groups')
            check(r['exact_singleton'] and r['unrelated_rows_unchanged']==n-1,'native merge receipt')
            if i:check(rows[i-1]['write_result']==r['write_parent'],'write chain')
            check((rows[i-1]['merge_result'] if i else rows[-1]['write_result'])==r['merge_parent'],'merge chain')
            total['first_reads']+=1;total['held_wrapper_reads']+=1;total['exact_merges']+=1;total['unrelated_rows']+=r['unrelated_rows_unchanged']
        for field in ('stock','legacy','orange'):
            pairs=sum(a[field+'_row']==b[field+'_row'] for a,b in itertools.combinations(rows,2))
            check(s['same_row_cross_address_pairs'][field]==pairs and s['unique_rows'][field]==len({x[field+'_row']for x in rows}),'alias count')
            total[field+'_aliases']+=pairs
        check(s['bank_digest_after_revoke']==rows[-1]['merge_result'],'revocation mutated bank')
        for i,v in enumerate(s['revocation']):
            if i==0:check(v['row'] is None and v['status']=='insufficient_evidence','revoked source revived');total['revoked_refusals']+=1
            else:check(v['row']==i and v['status']=='selected','unrelated source loss');total['unaffected_reads']+=1
        check(s['index_full_scan_exact']==3*n,'missing comparator')
        total['index_comparisons']+=s['index_full_scan_exact']
    return total

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path',type=Path);a=p.parse_args()
    print(json.dumps(verify(a.path),sort_keys=True,indent=2))
