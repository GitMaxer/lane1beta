import json,torch
from test_nightlab_04_replay_chronology import _bank,_baseline_pair,_row
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree

def main():
 torch.set_num_threads(2);rows=[]
 banks={'conflict':_baseline_pair()+[_row('A',2,17,13)],'gap':_baseline_pair()+[_row('A',4,18,16)],'origin':[_row('A',2,1,0),_row('A',3,2,1)],'mixed':_baseline_pair()+[_row('A',2,17,13),_row('A',0,12,None,source='b'),_row('A',1,17,12,source='b')],'consistent':_baseline_pair()+[_row('A',4,40,36)]}
 for name,records in banks.items():
  for direction in ('forward','reverse','auto'):
   for policy in ('legacy','provenance_only'):
    h=_bank(records);before=data_sha256(export_runtime_tree(h));r={};calls=[]
    ids=h.swr_replay(lambda _,e:calls.append(data_sha256(export_runtime_tree(e))),direction=direction,transition_policy=policy,transition_report=r)
    rows.append(dict(bank=name,direction=direction,policy=policy,before=before,after=data_sha256(export_runtime_tree(h)),ids=ids,receipt=r,callback=calls,ca3_nonzero=int(h.w_ca3_seq.count_nonzero())))
 print(json.dumps(rows,sort_keys=True,separators=(',',':')))
if __name__=='__main__':main()
