"""Standalone helper regression tests, no owner gate dependency."""
import unittest
from dataclasses import replace
from .incidence import compact_inventory as validate_atlas_inventory
from ..hkb.bound_world import world,record
from ..hkb.body import _id

class Tests(unittest.TestCase):
    def setUp(self):
        self.w=world(268501,12,reserved=("duplicate",));self.o=self.w.body
        record(self.o,"dup","duplicate",self.w.states["held-0"])
    def test_exact_nonmutating(self):
        o=self.o;a=o._atlas;maps=(o._active,o._postings,o._counts,o._members,a._sources,a._index,a._heads,a._history)
        epoch=a.epoch;before=tuple(o._journal)
        sources,metrics=validate_atlas_inventory(o)
        self.assertEqual(metrics["source_rows"],26)
        self.assertEqual(metrics["events_checked"],13)
        self.assertTrue(all(any(w.pin is pin for w in a._index[("event",e)]) for e,pins in sources.items() for pin in pins))
        self.assertEqual(a.epoch,epoch);self.assertEqual(tuple(o._journal),before)
        self.assertTrue(all(x is y for x,y in zip(maps,(o._active,o._postings,o._counts,o._members,a._sources,a._index,a._heads,a._history))))
    def test_missing_event_witness(self):
        key=("event",_id("lab","dup"));index=self.o._atlas._index
        index[key]=index[key][:1]
        with self.assertRaisesRegex(ValueError,"incomplete Atlas event witness inventory"):
            validate_atlas_inventory(self.o)
    def test_missing_event_key(self):
        self.o._atlas._index.pop(("event",_id("lab","dup")))
        with self.assertRaisesRegex(ValueError,"incomplete Atlas event witness inventory"):
            validate_atlas_inventory(self.o)
    def test_displaced_event_object(self):
        index=self.o._atlas._index; key=("event",_id("lab","dup"));other=("event",_id("lab","obs-held-0"))
        e=index[key][0];index[key]=(replace(e,observation=index[other][0].observation),*index[key][1:])
        with self.assertRaisesRegex(ValueError,"displaced or replaced exact Atlas event witness"):
            validate_atlas_inventory(self.o)
    def test_raw_annotation_changed(self):
        key="dup.red";pin,row=self.o._active[key]
        changed=replace(row,after=tuple((i,(.2,.3,.5)) for i,p in row.after))
        self.o._active[key]=(pin,changed)
        with self.assertRaisesRegex(ValueError,"raw source annotation disagreement"):
            validate_atlas_inventory(self.o)
    def test_hidden_unregistered_source(self):
        self.o._active.pop("dup.red")
        with self.assertRaisesRegex(ValueError,"unregistered active source inventory"):
            validate_atlas_inventory(self.o)
    def test_member_count_disagreement(self):
        self.o._members[next(iter(self.o._members))].pop()
        with self.assertRaisesRegex(ValueError,"incomplete source membership"):
            validate_atlas_inventory(self.o)

if __name__=="__main__":unittest.main()
