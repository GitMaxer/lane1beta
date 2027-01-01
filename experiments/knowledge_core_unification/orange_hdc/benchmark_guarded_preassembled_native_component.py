import json,sys,time,statistics
from pathlib import Path
import torch
from test_guarded_preassembled_native import NativePreassembled
from test_real_packed_source_bank import PackedSource
from native_flat_scope import t_sha
from native_source_synaptic_bank import digest
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree
def run():
 helper=NativePreassembled();a=helper.train(False);b=helper.train(True);reader=PackedSource();rows=[]
 try:
    for i in range(4):
      results={};tm={}
      for k,owner in ((('strict',a),('tiles',b))if i%2==0 else(('tiles',b),('strict',a))):
        t=time.perf_counter();results[k]=reader.read(owner);tm[k]=time.perf_counter()-t
      exact=torch.equal(results['strict'].view(torch.int32),results['tiles'].view(torch.int32))
      root=data_sha256(a[2].export_state_dict())==data_sha256(b[2].export_state_dict());mesh=data_sha256(a[1].moe_cortex.export_state_dict())==data_sha256(b[1].moe_cortex.export_state_dict());chem=data_sha256(export_runtime_tree(a[1].chemistry))==data_sha256(export_runtime_tree(b[1].chemistry))
      assert exact and root and mesh and chem and digest(a[-1].bank)==digest(b[-1].bank)
      rows.append(dict(panel=i,strict_s=tm['strict'],tiles_s=tm['tiles'],scores_sha=t_sha(results['strict']),exact=True,state_exact=root and mesh and chem))
    assert len(b[-1].packed_trace)==4 and all(z['preassembled_dense_call_eliminated']for z in b[-1].packed_trace)
    return dict(status='complete',prepare_s=b[-1].tile_prepare_seconds,logical_snapshot_bytes=b[-1].native_tiles.logical_bytes,rows=rows,median_paired_speedup=statistics.median(r['strict_s']/r['tiles_s']for r in rows),actual_real_physical_fixture_not_full_flat=True)
 finally:
    for t in(a,b):t[-1].close();t[3].fact_registry.close()
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(),indent=2)+'\n')
