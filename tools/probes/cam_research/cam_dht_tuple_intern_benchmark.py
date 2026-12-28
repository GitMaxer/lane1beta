"""Standalone bounded native DHT capacity/recall comparison; use PYTHONPATH=tests:."""
import copy,resource,time,json
from test_cam_dht_tuple_intern import make,compact,comp

def main():
    start=time.monotonic();h,codes=make(1024,1024);o=copy.deepcopy(h);r=compact(o)
    for eid in range(0,1024,32):
     q=h.episode_slot_codes[eid]
     assert h.retrieve_multiprobe(q,ca1_mismatch=.25,top_k=3)==o.retrieve_multiprobe(q,ca1_mismatch=.25,top_k=3)
     assert h.ppr_associative_recall(query_slot_codes=q,top_k=3)==o.ppr_associative_recall(query_slot_codes=q,top_k=3)
    q=codes()
    assert h.store_composite_episode(q,salience=.8,ca1_mismatch=.2)==o.store_composite_episode(q,salience=.8,ca1_mismatch=.2)
    assert 0 not in o.episodes_vsa and o.next_ep_id==1025 and comp.logical_owner_sha256(h)==comp.logical_owner_sha256(o)
    print(json.dumps(dict(receipt=r,matched_pairs=32,evicted=0,appended=1024,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,seconds=time.monotonic()-start)))

if __name__ == "__main__":
    main()
