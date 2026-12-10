"""Run the CPU greedy correctness gate independently of expert streaming."""
import argparse
import json
import subprocess


PROMPTS = {
    'code': 'def square(x):\n    """Return x squared."""\n',
    'repeat': 'The cat sat on the mat. The cat sat on the mat. The cat sat on the',
    'prose': 'A little fox heard a rustle behind the tree and',
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('binary')
    p.add_argument('models', nargs='+', help='Label=GGUF path; prefix label with checkpoint: for hybrid state rollback')
    draft = p.add_mutually_exclusive_group()
    draft.add_argument('--trie', action='store_true', help='Test the online trie without a phrase book')
    draft.add_argument('--raaga', metavar='BOOK', help='Test a book built for the sole target in this run')
    args = p.parse_args()
    if args.raaga and len(args.models) != 1:
        p.error('A phrase book belongs to one target model')
    for item in args.models:
        label, model = item.split('=', 1)
        checkpoint = label.startswith('checkpoint:')
        label = label.removeprefix('checkpoint:')
        for name, prompt in PROMPTS.items():
            argv = [args.binary, model, prompt, '48', '4']
            if checkpoint:
                argv.append('--checkpoint')
            if args.raaga:
                argv.extend(['--raaga', args.raaga])
            elif args.trie:
                argv.append('--trie')
            r = subprocess.run(argv, capture_output=True, text=True, timeout=90)
            trials = [json.loads(line) for line in r.stdout.splitlines() if line.startswith('{')]
            stderr = r.stderr.splitlines()
            cause = [line for line in stderr if 'error loading model:' in line]
            print(json.dumps(dict(model=label, prompt=name, checkpoint=checkpoint,
                                  exit_code=r.returncode, trials=trials,
                                  diagnostic=(cause + stderr[-2:]) if r.returncode else [])), flush=True)


if __name__ == '__main__':
    main()
