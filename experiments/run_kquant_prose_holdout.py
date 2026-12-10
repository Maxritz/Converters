"""Score predetermined disjoint windows in two Gutenberg prose works."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('evaluator')
    p.add_argument('moby', type=Path)
    p.add_argument('pride', type=Path)
    p.add_argument('models', nargs='+', help='name=path; original first')
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as d:
        window = Path(d) / 'window.txt'
        for document in (a.moby, a.pride):
            source = document.read_bytes()
            text = source.decode('utf-8-sig').replace('\r\n','\n')
            for offset in (20000, 50000, 90000, 130000):
                window.write_text(text[offset:offset+900], encoding='utf-8')
                ref = None
                for model in a.models:
                    name, path = model.split('=',1)
                    run = subprocess.run([a.evaluator, path, str(window), 'The'],
                                         capture_output=True, text=True, timeout=90)
                    if run.returncode:
                        raise RuntimeError(run.stderr[-2000:])
                    row = json.loads(run.stdout)
                    ids = row['teacher_argmax']
                    if ref is None:
                        ref = ids
                    agree = sum(x == y for x,y in zip(ref,ids,strict=True))
                    print(json.dumps(dict(document=document.name, sha256=hashlib.sha256(source).hexdigest(),
                                          offset=offset, model=name, n=row['n'], loss=row['loss'], agree=agree)),flush=True)


if __name__ == '__main__':
    main()
