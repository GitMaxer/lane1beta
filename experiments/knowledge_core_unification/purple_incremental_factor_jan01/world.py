"""Independent actual owner CAS mask-churn schedule, no answer-dependent picks."""
from ..hkb.lattice import Field
from ..hkb.hybrid_benchmark import key
from ..purple_compact_relational_cue_jan01.world import write_packet
from ..purple_hkb_delta_issuance_jan01.issuance import Write
from ..purple_integer_issued_query_jan01.world import operations

def schedule(f,p,r):
    ids=list(f);n=len(ids);targets=[5,14,21,31,n//2+5,n//2+14];reserved={n-2,n-1,n//3,3};seen=set();out=[]
    for i in targets:
        if i>=n or i in reserved or i in seen:continue
        seen.add(i);w=ids[i];old=f[w];# Remove one actual observed facet, then exact restore.
        new=Field(tuple(old.rows[:-1]));k=key(w,p[w]);out.append(('mask_delete:'+w,k,tuple(Write(write_packet(w,z,new,p[w],1),0)for z in ('red','blue'))));out.append(('mask_restore:'+w,k,tuple(Write(write_packet(w,z,old,p[w],2),1)for z in ('red','blue'))))
    warm={'revision':ids[-2],'weak_witness':ids[3],'qualify_spare':ids[3],'conflict':ids[n//3],'restore_conflict':ids[n//3],'revoke':ids[-1],'reacquire':ids[0],'ABA_restore':ids[-2]}
    for name,ops in operations(f,p,r):
        w=warm[name];out.append((name,key(w,p[w]),ops))
    return out
