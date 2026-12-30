#!/usr/bin/env python3
"""Prospective static memory sizing; never constructs Flat or native weights."""
import argparse,hashlib,json
from pathlib import Path
BASE_MEASURED_PEAK_RSS_KIB=1029556
BASE_WIDTH=256
SCALE_WIDTH=512
ZONES=4
FEATURES=516
VOCAB=50257
def contact_count(n):return ZONES*(2*n*n+64*n)
def main():
    p=argparse.ArgumentParser();p.add_argument("--runtime",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    # GenesisSynapse contact-wise allocated FP32 fields:
    floats=("w_slow","w_fast","eligibility","tag","u_syn","spine_age","spine_health","pnn_maturity","si_omega","si_importance","si_w_anchor")
    bytes_per_contact=4*len(floats)+1+1+2+2 # mask bool, scaffold int8, replay/sleep int16
    base=contact_count(BASE_WIDTH);scale=contact_count(SCALE_WIDTH);delta=(scale-base)*bytes_per_contact
    projected=BASE_MEASURED_PEAK_RSS_KIB+5*(delta//1024)+512*1024
    files=["ziwago/core/synapse.py","ziwago/cortex/column.py","ziwago/cortex/moe_cortex.py","ziwago/cortex/son_reflection.py","ziwago/cortex/spiking_language.py","ziwago/cognition/language/coincidence_sll.py","ziwago/organism/flat.py","ziwago/organism/integrated.py","ziwago/chemistry/volume.py"]
    result=dict(baseline_owner_measured_peak_RSS_KiB=BASE_MEASURED_PEAK_RSS_KIB,baseline_width=BASE_WIDTH,scale_width=SCALE_WIDTH,zones=ZONES,
        baseline_genesis_contact_count=base,scale_genesis_contact_count=scale,bytes_per_contact=bytes_per_contact,FP32_contact_fields=floats,
        incremental_persistent_cortex_bytes=delta,incremental_persistent_cortex_MiB=delta/1024**2,
        constant_W_shape=[FEATURES,VOCAB],constant_W_FP32_bytes=FEATURES*VOCAB*4,constant_W_MiB=FEATURES*VOCAB*4/1024**2,
        incremental_mesh_encoder_bytes=(SCALE_WIDTH-BASE_WIDTH)*256*4,
        expected_native_spike_raster=[ZONES,1,SCALE_WIDTH],expected_native_spike_elements=ZONES*SCALE_WIDTH,native_observer_max_elements=4096,
        estimate_formula="measured4057 peak + 5x incremental GenesisSynapse persistent bytes (live/pristine/evaluation/restore/temporary allowance) +512MiB unitemized scale allowance",
        estimated_peak_RSS_KiB=projected,estimated_peak_RSS_MiB=projected/1024,
        original_start_floor_KiB=5033165,added_start_floor_KiB=5800000,original_active_floor_KiB=1572864,
        original_RSS_cap_KiB=2936012,additional_RSS_cap_KiB=2600000,wall_cap_seconds=3600,raw_cap_MiB=768,
        runtime_file_SHA256={f:hashlib.sha256((a.runtime/f).read_bytes()).hexdigest()for f in files},
        owner_allocated=False,limitations="Static sizing sensitivity estimate, not guaranteed maximum RSS or runtime. Some local dense operations scale quadratically. Compare only under strict actual resource guard; no downgrade or timeout extension.")
    if not (projected<2600000 and ZONES*SCALE_WIDTH<=4096 and SCALE_WIDTH%128==0 and 4*128+4==FEATURES):raise RuntimeError("prospective static scale estimate rejected")
    with a.out.open("x")as f:json.dump(result,f,sort_keys=True,indent=2,allow_nan=False)
if __name__=="__main__":main()
