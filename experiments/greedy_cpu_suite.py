"""Run paired live greedy/speculative CPU comparisons and retain parity failures."""
import argparse
import json
import subprocess


PROMPTS = [
    'Once upon a time, a little fox walked into the forest.',
    'The sky is blue because',
    'Alice put an apple on the table. Then she',
    'The cat sat on the mat. The cat sat on the mat. The cat sat on the',
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('binary')
    p.add_argument('model')
    args = p.parse_args()
    for mode in ('batched', 'serial_ubatch'):
        for i, prompt in enumerate(PROMPTS):
            command = [args.binary, args.model, prompt, '64', '4']
            if mode == 'serial_ubatch':
                command.append('--serial-ubatch')
            run = subprocess.run(command, capture_output=True, text=True)
            trials = [json.loads(line) for line in run.stdout.splitlines()]
            if run.returncode and (not trials or trials[-1]['parity']):
                raise RuntimeError(run.stderr[-4000:])
            print(json.dumps(dict(mode=mode, prompt_index=i, trials=trials,
                                  diagnostic=run.stderr.splitlines()[-2:] if run.returncode else [])), flush=True)


if __name__ == '__main__':
    main()
