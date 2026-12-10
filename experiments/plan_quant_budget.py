"""Exact integer-byte multiple-choice DP over measured additive loss proxies.

Input: {"fixed_bytes": int, "groups": {name: [{"format": str,
"bytes": int, "loss": float}, ...]}}. Costs must include format-specific
padding when applicable. Verify the complete GGUF after materializing.
"""
import argparse
import json
import math


def plan(groups, fixed_bytes, budget, exact=False):
    if not isinstance(fixed_bytes, int) or not isinstance(budget, int) or not 0 <= fixed_bytes <= budget:
        raise ValueError('invalid byte budget')
    if not groups or any(not options for options in groups.values()):
        raise ValueError('need at least one option per group')
    states = {fixed_bytes: (0., ())}
    for name, options in groups.items():
        next_states = {}
        for option in options:
            cost, loss = option['bytes'], option['loss']
            if not isinstance(cost, int) or cost <= 0 or not math.isfinite(loss):
                raise ValueError(f'invalid option in {name}')
            for used, (score, path) in states.items():
                new_cost, new_score = used + cost, score + loss
                if new_cost <= budget and (new_cost not in next_states or new_score < next_states[new_cost][0]):
                    next_states[new_cost] = (new_score, (*path, (name, option['format'])))
        if exact:
            states = next_states
        else:
            states = {}
            best = math.inf
            for used, pair in sorted(next_states.items()):
                if pair[0] < best:
                    states[used] = pair
                    best = pair[0]
        if not states:
            raise ValueError(f'budget infeasible after {name}')
    if exact and budget not in states:
        raise ValueError('exact budget is not reachable with the given options')
    used = budget if exact else min(states, key=lambda n: (states[n][0], n))
    return dict(bytes=used, slack_bytes=budget-used, loss_proxy=states[used][0], assignment=dict(states[used][1]))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('options')
    p.add_argument('budget', type=int)
    p.add_argument('--exact', action='store_true')
    a = p.parse_args()
    with open(a.options) as f:
        data = json.load(f)
    print(json.dumps(plan(data['groups'], data['fixed_bytes'], a.budget, a.exact), indent=2))
