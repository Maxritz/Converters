"""Compare suffix copy, trie and frozen-motion phrase priors on CPU."""
import argparse
import json
import subprocess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('binary')
    p.add_argument('model')
    p.add_argument('book')
    p.add_argument('--taala', help='Compare the ungated book against this cyclic cap schedule')
    args = p.parse_args()
    modes = [('suffix', []), ('trie', ['--trie']), ('raaga', ['--raaga', args.book])]
    if args.taala is not None:
        modes = [('raaga', ['--raaga', args.book]), ('taala', ['--raaga', args.book, '--taala', args.taala])]
    for case, prompt in enumerate(('The sky is blue because', 'A turtle stood at the edge of the pond and')):
        for mode, flags in modes:
            for serial in (False, True):
                command = [args.binary, args.model, prompt, '48', '4', *flags]
                if serial:
                    command += ['--serial-ubatch']
                run = subprocess.run(command, capture_output=True, text=True, timeout=60)
                trials = [json.loads(line) for line in run.stdout.splitlines()]
                if not trials or (run.returncode and trials[-1]['parity']):
                    raise RuntimeError(run.stderr[-4000:])
                print(json.dumps(dict(case=case, mode=mode, serial=serial, trials=trials,
                                      caps=args.taala if mode == 'taala' else None,
                                      diagnostic=run.stderr.splitlines()[-2:] if run.returncode else [])), flush=True)


if __name__ == '__main__':
    main()
