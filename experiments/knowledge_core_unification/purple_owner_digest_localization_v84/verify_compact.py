"""Verify published compact exact tensor receipts against full streamed audit, without PyTorch."""
import argparse,gzip,hashlib,json,struct
from pathlib import Path
def need(ok,msg):
    if not ok:raise ValueError(msg)
def native_string_sha(s):
    b=s.encode('utf-8');return hashlib.sha256(b'ziwago.trainer-handoff.data.v1\0'+b's'+struct.pack('>Q',len(b))+b).hexdigest()
def check(audit,compact):
    a=json.loads(audit.read_text())
    with gzip.open(compact,'rt')as f:j=json.load(f)
    need(set(j)=={'stock/pre','capture/pre','stock/post','capture/post'},'exact compact arm/phase inventory')
    for phase in ('pre','post'):
        p=a[phase]
        for arm in ('stock','capture'):
            key=arm+'/'+phase;q=j[key];h=q['header']
            need(q['full_manifest_sha']==a['archive'][key+'.json.gz']['sha256'],'exact full raw manifest provenance')
            need(h['full_owner_digest']==p[arm+'_digest'] and h['root_digests']==p[arm+'_roots'],'exact native full and component digests')
            need(h['owner_paths']==p[arm+'_paths'] and h['tensor_leaves']==len(q['tensor_leaves'])==p['tensor_leaves_'+arm],'exact tensor path coverage')
            paths=[json.dumps(r['path'],separators=(',',':'))for r in q['tensor_leaves']]
            need(len(set(paths))==len(paths) and all(r['type']=='tensor'and len(r['sha'])==64 for r in q['tensor_leaves']),'unique typed tensor fingerprints')
            need(all(native_string_sha(r['iso_literal'])==r['sha'] for r in q['observed_at']),'exact native framed timestamp SHA')
        eq=j['stock/'+phase]['tensor_leaves']==j['capture/'+phase]['tensor_leaves']
        need(eq==(p['tensor_mismatch']==0),'compact tensor comparison agrees with full-tree audit')
        print(phase,'compact tensor leaves',len(j['stock/'+phase]['tensor_leaves']),'exact match',eq)
    p=a['post'];aa=j['stock/post']['observed_at'];bb=j['capture/post']['observed_at']
    need(len(aa)==len(bb)==24,'complete actual 24 timestamp records')
    need([r['path'][2]for r in aa]==list(range(24)) and [r['path'][2]for r in bb]==list(range(24)),'exact record indices')
    need([r['path']for r in aa]==[r['path']for r in bb],'exact timestamp path identities')
    need(p['exact_observed_at_only'] and p['mismatch_counts']=={'observed_at':24} and not p['strict_owner_parity'],'timestamp-only still strict fail')
    need(p['mismatches'] and [r['stock']for r in p['mismatches']]==aa and [r['capture']for r in p['mismatches']]==bb,'exact 24 differing leaf receipts')
    need(a['strict_result']=='FAIL_OWNER_PARITY_DO_NOT_PROMOTE' and not a['strict_owner_pass'],'no owner gate waiver')
    print('24 native timestamp hashes exact, strict owner FAIL (not waived)')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--audit',type=Path,default=Path(__file__).with_name('AUDIT.json'));p.add_argument('--compact',type=Path,default=Path(__file__).with_name('TENSOR_RECEIPTS.json.gz'));x=p.parse_args();check(x.audit,x.compact)
