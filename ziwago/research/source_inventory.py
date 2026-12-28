"""Resolve a matched experiment's original public source inventory fail-closed."""
from pathlib import Path
import json

def matched_inventory_rows(report,root,expected_manifest):
    if "inventory" in report:
        if type(report["inventory"]) is not list:raise ValueError("invalid source inventory")
        return report["inventory"]
    refs=[report.get("matched_inventory")]
    if "additional_matched_inventory" in report:refs.append(report["additional_matched_inventory"])
    root=Path(root).resolve();rows=[]
    for ref in refs:
        if type(ref) is not str:raise ValueError("source manifest present without inventory or matched reference")
        p=Path(ref)
        if not p.is_absolute():p=root.parent.parent/p
        p=p.resolve()
        if not p.is_relative_to(root) or not p.is_file():raise ValueError("matched source inventory missing or outside research root")
        z=json.loads(p.read_text())
        if not isinstance(z,dict) or z.get("asset_hashes")!=expected_manifest or type(z.get("inventory")) is not list:
            raise ValueError("matched source identity mismatch")
        rows.extend(z["inventory"])
    return rows
