"""Exact canonical JSON equality for live vs serialized native receipts.
Tuples/lists have the same JSON array representation; no float tolerance,
key dropping, shape reduction or outcome-only comparison.
"""
import json

def encoded(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8')
def equal(a,b):return encoded(a)==encoded(b)
