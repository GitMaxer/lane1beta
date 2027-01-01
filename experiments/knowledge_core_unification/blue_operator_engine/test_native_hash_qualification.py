import numpy as np
from .native_hash_qualification import fixed_kernel,source_partitions,physical_distinguishability,ARMS,Geometry,GenerationCase,hash_proof
from .native_operator_bank import KernelReader


def test_fixed_injective_same_sign_storage_topology():
    g=Geometry(900);ks=[fixed_kernel(g,14231,a)for a in ARMS];pp=[hash_proof(k)for k in ks]
    for name in ks[0].bank.sketches:
        a=ks[0].bank.sketches[name]
        for k,r in zip(ks[1:],pp[1:]):
            b=k.bank.sketches[name];assert b.nbytes==a.nbytes and np.array_equal(a.left_sign,b.left_sign)and np.array_equal(a.right_sign,b.right_sign)
            assert r[name]['left']['nullity']==r[name]['right']['nullity']==0
    rr=[KernelReader(k,'hybrid',np.zeros((8,64,3)),np.zeros((65,8)))for k in ks]
    assert len({(r.nbytes,r.prepared_bytes,r.prepared.node_count)for r in rr})==1


def test_source_partitions_fit_only_and_stage():
    rows=[dict(key=(i,j,c),stage='A'if c<3 else 'B',split='fit'if i<2 else 'cal'if i==2 else 'held')for i in range(4)for j in range(3)for c in range(4)]
    for stage in ('A','B'):
        w,g=source_partitions(rows,stage);assert all(r['split']=='fit'for r in w+g);assert not {r['key']for r in w}&{r['key']for r in g}
        assert len(w)+len(g)==(18 if stage=='A'else 24)


def test_actual_receipt_collision_count_cross_label():
    a=GenerationCase('a','fit','a',('red',));b=GenerationCase('b','fit','b',('blue',))
    logs=[]
    for p in ('a','b'):
        logs+=[dict(kind='ca3_prepared',prompt=p,query='same',poles=['same'],pole_indices=[0]),dict(kind='post_read',prompt=p,pos=0,frame=p,raw='same',presented=p,physical_transport=p),dict(kind='token_result',prompt=p,pos=0,score_hash=p,eventful=True)]
    d=physical_distinguishability(logs,[a,b]);assert d['metrics']['C']['cross_label_exact_pairs']==0 and d['metrics']['ca3_query']['cross_label_exact_pairs']==1 and d['first_eventful']==2
