"""Offline integer KV shell policy smoke test; no runtime attention changes."""
import json
import random

BLOCK_TOKENS = 32
MAX_MASS = 65535


def update_mass(old, sample):
    """Q0 integer EMA (alpha=1/8), round to nearest and saturate."""
    sample = max(0, min(MAX_MASS, sample))
    return (7 * old + sample + 4) >> 3


def tier(distance, mass, anchor=False):
    if anchor or distance <= 2:
        return 0
    radius = mass >> 6
    if distance <= radius:
        return 0
    if distance <= radius + (radius >> 1):
        return 1
    if distance <= radius << 1:
        return 2
    return 3


def choose(now, mass, budget, anchors=()):
    """Return at most budget resident page IDs, including up to 3 recent pages.

    This is a replay ranker, not an eviction engine: tiers score candidates;
    the policy does not pretend an evicted page can be recovered for free.
    """
    recent = set(range(max(0, now-2), now+1))
    if budget < len(recent):
        raise ValueError('budget must cover protected recent pages')
    valid_anchors = sorted({b for b in anchors if 0 <= b <= now} - recent, reverse=True)
    protected = recent | set(valid_anchors[:max(0,min(budget-len(recent),2))])
    order = sorted((b for b in range(now+1) if b not in protected),
                   key=lambda b: (tier(now-b,mass[b]),-mass[b],-b))
    return protected | set(order[:budget-len(protected)])


def replay(periodic, budget=12, steps=192):
    rng = random.Random(48)
    mass = [0]*steps
    retained = {k:0 for k in ('recent','ema_shell','shell_sam')}
    for now in range(steps):
        # Select before revealing current attention; all arms get equal pages.
        anchors = range(0,now+1,16)
        selections = dict(recent=set(range(max(0,now-budget+1),now+1)),
                          ema_shell=choose(now,mass,budget),
                          shell_sam=choose(now,mass,budget,anchors))
        far = (now//16-1)*16 if periodic and now >= 16 else rng.randrange(now+1)
        weighted = [(now,27500),(max(0,now-2),10000),(far,28035)]
        for mode, resident in selections.items():
            assert len(resident) == min(budget,now+1)
            retained[mode] += sum(weight for page,weight in weighted if page in resident)
        score = [0]*(now+1)
        for page,weight in weighted:
            score[page] += weight
        for page,value in enumerate(score):
            mass[page] = update_mass(mass[page],value)
    return {k:v/(steps*65535) for k,v in retained.items()}


if __name__ == '__main__':
    print(json.dumps(dict(block_tokens=BLOCK_TOKENS, resident_pages=12,
                          planted_periodic=replay(True), random_distant=replay(False)),indent=2))
