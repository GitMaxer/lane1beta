from pathlib import Path
import json,sys,dataclasses
import panel as rp
from benchmark_prepared_fact_view import actual
from private_bank_dependency import build,requalify,snapshot_pin
def run(raw,manifest):
 snaps=build(raw.read_bytes(),json.loads(manifest.read_text()));rows=[]
 for mode in ('original','query_revoked','fact_revoked','unrelated_query_revoked','unrelated_fact_revoked','forged_evidence','omitted_dependency','stale_evidence'):
    qreg,facts,qs=actual();queries={a.source_id:(a,b,op)for a,b,op in qs};d=snaps[-1].dependencies[0];q=next(q for q in rp.source_panel()if q.source_id==d.source)
    try:
      panel=snaps
      if mode=='query_revoked':qreg.revoke(queries[d.source][0].occurrence_id)
      elif mode=='unrelated_query_revoked':
        sid=next(s for s in queries if s not in {d.source for d in snaps[-1].dependencies});qreg.revoke(queries[sid][0].occurrence_id)
      elif mode in ('fact_revoked','unrelated_fact_revoked'):
        witness=next(f for f in rp.observed_facts()if (f.context.literal==q.context.literal and getattr(f,q.cue.role).literal==q.cue.literal)==(mode=='fact_revoked'))
        row=next(z for z in facts.sources._occ.values()if z.source_id==witness.source_id and z.role=='giver');facts.sources.revoke(row.occurrence_id)
      elif mode in ('forged_evidence','stale_evidence'):
        panel=tuple(dataclasses.replace(s,dependencies=(dataclasses.replace(s.dependencies[0],fact_digest='0'*64),*s.dependencies[1:]))for s in snaps)
      elif mode=='omitted_dependency':panel=tuple(dataclasses.replace(s,dependencies=s.dependencies[1:])for s in snaps)
      if mode in('forged_evidence','omitted_dependency'):
        refused=0
        for s,original in zip(panel,snaps):
          try:requalify(s,qreg,facts,queries,snapshot_pin(original))
          except (ValueError,RuntimeError):refused+=1
        assert refused==len(snaps);rows.append(dict(mode=mode,external_pin_refused=refused));continue
      z=[requalify(s,qreg,facts,queries,snapshot_pin(s)if mode=='stale_evidence'else snapshot_pin(original))for s,original in zip(panel,snaps)];rows.append(dict(mode=mode,results=z))
      if mode in('original','unrelated_query_revoked','unrelated_fact_revoked'):assert all(t['all_current']for t in z)
      elif mode in('query_revoked','fact_revoked','stale_evidence'):assert not any(t['all_current']for t in z)
    finally:facts.close()
 return dict(status='complete',dependencies=len(snaps[-1].dependencies),phases=len(snaps),rows=rows,no_native_restore=True)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(Path(sys.argv[2]),Path(sys.argv[3])),indent=2)+'\n')
