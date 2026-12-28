import json
import pytest
from ziwago.research.source_inventory import matched_inventory_rows

def test_inventory_reference_bound_to_research_root(tmp_path):
    root=tmp_path/"reports"/"research";p=root/"source"/"inventory.json";p.parent.mkdir(parents=True)
    m={"source":"hash"};items=[{"index":"x","split":"Train"}];p.write_text(json.dumps({"asset_hashes":m,"inventory":items}))
    assert matched_inventory_rows({"matched_inventory":"reports/research/source/inventory.json"},root,m)==items
    assert matched_inventory_rows({"matched_inventory":str(p)},root,m)==items
    assert matched_inventory_rows({"matched_inventory":str(p),"additional_matched_inventory":str(p)},root,m)==items+items
    with pytest.raises(ValueError):matched_inventory_rows({"matched_inventory":str(p)},root,{"source":"wrong"})
    with pytest.raises(ValueError):matched_inventory_rows({"matched_inventory":str(tmp_path/"outside.json")},root,m)
    with pytest.raises(ValueError):matched_inventory_rows({},root,m)
