"""Verify historical source bytes; never re-pin to make a run pass."""
from hashlib import sha256
from pathlib import Path
import argparse,json,subprocess


def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);a=p.parse_args()
    root=Path(__file__).resolve().parents[3];pins=json.loads(Path(__file__).with_name('SOURCE_PINS.json').read_text())
    for name,pin in pins['git_blob_sha1'].items():
        path=root/name
        assert path.is_file(),f'missing pinned file {name}'
        actual=subprocess.check_output(['git','hash-object',str(path)],text=True).strip()
        assert actual==pin,f'source drift: {name}'
    for name,pin in pins['tokenizer_sha256'].items():
        assert sha256((a.assets/'data/gpt2'/name).read_bytes()).hexdigest()==pin,f'asset drift: {name}'
    print('Source and tokenizer pins exact')

if __name__=='__main__':main()
