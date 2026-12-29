"""Compare actual native-ID streams of the two exploratory lexical arms."""
import argparse
import json
from pathlib import Path

import amnl_unigram_reference as uni
from amnl_native_pilot import ASSET_SHA, TEST_TEXT, canonical, inventory, lexicons, mapped, model


def main():
    import hashlib
    p = argparse.ArgumentParser()
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    for name, pin in ASSET_SHA.items():
        if hashlib.sha256((args.assets / 'data/gpt2' / name).read_bytes()).hexdigest() != pin:
            raise ValueError('tokenizer asset digest mismatch')
    c = model(args.assets, 71)
    try:
        native, _, byte_ids = inventory(c)
        _, _, amnl, u, up = lexicons()
        rows = []
        for text in TEST_TEXT:
            raw = canonical(text)
            a = mapped(amnl.encode(raw), amnl, native, byte_ids)
            b = mapped(uni.encode(raw, u, up), u, native, byte_ids)
            rows.append({'source': text, 'frequency_amnl_native_ids': a,
                         'unigram_native_ids': b, 'identical': a == b})
        result = {'status': 'synthetic_exploratory', 'asset_sha256': ASSET_SHA,
                  'identical_streams': sum(r['identical'] for r in rows),
                  'cases': len(rows), 'rows': rows}
        with args.output.open('x', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
            f.write('\n')
        print(json.dumps({'identical_streams': result['identical_streams'], 'cases': len(rows)}))
    finally:
        c.close()


if __name__ == '__main__':
    main()
