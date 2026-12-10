"""Small reproducible text/code/math smoke comparison for ternary experts."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

CASES = {
    'austen': ('Emma Woodhouse, handsome, clever, and rich, with a comfortable home and happy disposition, seemed to unite some of the best blessings of existence; and had lived nearly twenty-one years in the world with very little to distress or vex her. She was the youngest of the two daughters of a most affectionate, indulgent father; and had, in consequence of her sister’s marriage, been mistress of his house from a very early period.', 'The door had been left unlocked. When Mara stepped inside,'),
    'melville': ('Call me Ishmael. Some years ago—never mind how long precisely—having little or no money in my purse, and nothing particular to interest me on shore, I thought I would sail about a little and see the watery part of the world. It is a way I have of driving off the spleen and regulating the circulation.', 'The capital of France is'),
    'code': ('def sum_of_squares(values):\n    total = 0\n    for value in values:\n        total += value * value\n    return total\n\nassert sum_of_squares([2, 3]) == 13\nassert sum_of_squares([]) == 0\n', 'def is_even(n: int) -> bool:\n    return'),
    'math': ('Add the ones first. For 47 + 28, seven plus eight equals fifteen, so write five and carry one. Then four plus two plus one equals seven. The answer is 75. For 56 + 27, six plus seven equals thirteen, so write three and carry one. Five plus two plus one equals eight. The answer is 83.', 'Question: What is 47 + 28?\nAnswer:'),
    'repeat': ('red green blue red green blue red green blue ' * 12, 'red green blue red green blue red green blue'),
    'facts': ('A triangle has three sides. A square has four sides of equal length and four right angles. A hexagon has six sides. The interior angles of a triangle in a Euclidean plane sum to 180 degrees. Each interior angle of an equilateral triangle measures 60 degrees.', 'A triangle has'),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runner')
    p.add_argument('models', nargs='+', help='name=path; first is baseline')
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as d:
        source = Path(d) / 'text.txt'
        for case, (text, prompt) in CASES.items():
            source.write_text(text, encoding='utf-8')
            ref = None
            for model in a.models:
                name, path = model.split('=', 1)
                run = subprocess.run([a.runner, path, str(source), prompt], text=True,
                                     capture_output=True, timeout=90)
                if run.returncode:
                    print(json.dumps(dict(case=case, model=name, error=run.stderr[-1800:])), flush=True)
                    continue
                row = json.loads(run.stdout)
                row['text'] = bytes.fromhex(row.pop('text_hex')).decode('utf-8', errors='replace')
                if ref is None:
                    ref = row
                if row['n'] != ref['n']:
                    raise RuntimeError('token counts differ')
                agree = sum(x == y for x, y in zip(row['teacher_argmax'], ref['teacher_argmax'], strict=True))
                first_diff = next((i for i,(x,y) in enumerate(zip(row['generated'],ref['generated'])) if x != y), None)
                if first_diff is None and len(row['generated']) != len(ref['generated']):
                    first_diff = min(len(row['generated']),len(ref['generated']))
                print(json.dumps(dict(case=case, model=name, agree=agree, first_diff=first_diff, **row)), flush=True)


if __name__ == '__main__':
    main()
