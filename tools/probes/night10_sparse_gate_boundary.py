"""Read-only controlled PDSR gate boundary, not a G3 fault claim."""
import json
import torch

from ziwago.core.synapse import GenesisSynapse, USSynapseCfg


def main():
    rows=[]
    for magnitude in (1e38,-1.):
        for telemetry in (False,True):
            s=GenesisSynapse(4,4,USSynapseCfg(density=1.),seed=7,
                             collect_telemetry=telemetry)
            s.enable_block_sparse=True;s.block_size=4
            s.w_slow.fill_(1.)
            x=torch.full((1,4),magnitude)
            hint=torch.full((1,4),-1.)
            out,gate=s.drive_pdsr(x,apical_subspace_hint=hint,
                                 return_transmission_gate=True)
            rows.append(dict(input=magnitude,telemetry=telemetry,
                             gate=gate[1].tolist(),
                             output=[str(float(v)) for v in out.flatten()],
                             finite=bool(torch.isfinite(out).all()),
                             sign_bits=torch.signbit(out).tolist(),
                             weight_bounds=s._slow_weight_bounds()))
    print(json.dumps(rows,sort_keys=True))


if __name__=='__main__':
    main()
