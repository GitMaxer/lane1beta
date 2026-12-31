"""Generate opt-in passive capture patch against exact current native source."""
from pathlib import Path
import argparse,difflib,shutil
def change(path,edits):
    s=path.read_text();new=s
    for old,v in edits:
        if new.count(old)!=1:raise ValueError(f'patch anchor {path}: {old[:80]}')
        new=new.replace(old,v)
    return new
def prepare(repo,dest):
    repo=Path(repo);dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    if (dest/'ziwago').exists():raise ValueError('destination already contains package')
    shutil.copytree(repo/'ziwago',dest/'ziwago',ignore=shutil.ignore_patterns('__pycache__'))
    files={
    'ziwago/cortex/column.py':[
      ('    voltage_rows: Optional[tuple] = None\n','    voltage_rows: Optional[tuple] = None\n    basal_compartment: Optional[torch.Tensor] = None\n'),
      ('             role_vsa_basal_drive: Optional[torch.Tensor] = None) -> ColumnOut:','             role_vsa_basal_drive: Optional[torch.Tensor] = None,\n             capture_basal_compartment: bool = False) -> ColumnOut:'),
      ('        factors = {} if integration_trace is not None else None\n        out = self.pyr.step(basal,','        # Optional transient physical witness: exact argument before integrator.\n        basal_compartment = basal.detach().clone() if capture_basal_compartment else None\n        factors = {} if integration_trace is not None else None\n        out = self.pyr.step(basal,'),
      ('                         cell_contacts=cell_contacts, voltage_rows=voltage_rows)','                         cell_contacts=cell_contacts, voltage_rows=voltage_rows,\n                         basal_compartment=basal_compartment)')],
    'ziwago/cortex/moe_cortex.py':[
      ('    router_input: Optional[torch.Tensor] = None  # [batch, n_in]\n','    router_input: Optional[torch.Tensor] = None  # [batch, n_in]\n    # Opt-in exact native pyramidal basal argument, active zones only.\n    basal_compartment_by_zone: Optional[Dict[int, torch.Tensor]] = None\n'),
      ('        cell_contacts = {} if getattr(self, "capture_cell_contacts", False) else None\n','        cell_contacts = {} if getattr(self, "capture_cell_contacts", False) else None\n        basal_compartment_by_zone = ({} if getattr(self, "capture_zone_basal_compartment", False) else None)\n'),
      ('                **({"capture_cell_contacts": True} if cell_contacts is not None else {}),\n','                **({"capture_cell_contacts": True} if cell_contacts is not None else {}),\n                **({"capture_basal_compartment": True} if basal_compartment_by_zone is not None else {}),\n'),
      ('            zone_spikes[cid] = col_out.s.detach()\n','            zone_spikes[cid] = col_out.s.detach()\n            if basal_compartment_by_zone is not None:\n                witness = getattr(col_out, "basal_compartment", None)\n                if not isinstance(witness, torch.Tensor):\n                    raise RuntimeError("active column missing actual basal compartment witness")\n                basal_compartment_by_zone[int(cid)] = witness\n'),
      ('            router_input=x_in.detach().clone(),\n','            router_input=x_in.detach().clone(),\n            basal_compartment_by_zone=basal_compartment_by_zone,\n')]}
    chunks=[]
    for f,edits in files.items():
        a=(repo/f).read_text();b=change(repo/f,edits);(dest/f).write_text(b)
        chunks.extend(difflib.unified_diff(a.splitlines(keepends=True),b.splitlines(keepends=True),fromfile='a/'+f,tofile='b/'+f))
    return ''.join(chunks)
def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--dest',type=Path,required=True);p.add_argument('--patch',type=Path,required=True);a=p.parse_args();a.patch.write_text(prepare(a.repo,a.dest))
if __name__=='__main__':main()
