#!/usr/bin/env python3
"""Additive exact original G13h runner clone: only receipt container normalization.
No changed physical source, model, intervention, conditions, seed or schedule.
"""
from pathlib import Path
from source_protocol_common import sha,require
from normalize_g13h_receipt_v2 import normalized_motor_sink,MARKER
D=Path(__file__).parent
ORIGINAL_SHA='3b54ace8a03274ab21f4667f0388198196996a93368301c71ed824c964c2a7be'

def patched_source():
    p=D/'run_g13h_factorial_native.py';b=p.read_bytes();require(sha(b)==ORIGINAL_SHA,'exact frozen original factorial runner');s=b.decode();replacements=(('G13H_SOURCE_PINS.json','G13H_V2_SOURCE_PINS.json'),('OrderMotorFactorialScope(core,source,cs,cell,motor.append,read_only=True)','OrderMotorFactorialScope(core,source,cs,cell,normalized_motor_sink(motor.append),read_only=True)'),("emit(dict(stage='start',seed=SEED,","emit(dict(stage='start',mechanical_v2=MARKER,seed=SEED,"))
    for a,z in replacements:require(s.count(a)==1,'unique original live receipt / pin / metadata seam');s=s.replace(a,z,1)
    return p,s

def main():
    p,s=patched_source();ns=dict(__name__='_g13h_receipt_normalization_v2',__file__=str(p),normalized_motor_sink=normalized_motor_sink,MARKER=MARKER);exec(compile(s,str(p),'exec'),ns);ns['main']()
if __name__=='__main__':main()
