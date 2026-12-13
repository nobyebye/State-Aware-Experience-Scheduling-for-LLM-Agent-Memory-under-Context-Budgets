"""Mean input tokens per turn state (calibration file), for full / phase_switch / js@8. Analysis only."""
import collections, json, sys
sys.stdout.reconfigure(encoding='utf-8')
path = sys.argv[1]
CONDS = ['full', 'phase_switch', 'js@8']
PH = ['initial', 'after_error', 'after_success']
recs = {}
for line in open(path, encoding='utf-8'):
    r = json.loads(line)
    if r['condition'] in CONDS and r.get('status') != 'infrastructure_error':
        recs[r['run_key']] = r
tok = collections.defaultdict(list); mem = collections.defaultdict(list); runs = collections.Counter()
for r in recs.values():
    runs[r['condition']] += 1
    assert sum(t['tokens']['input'] for t in r['turns']) == r['input_tokens']
    for t in r['turns']:
        tok[(r['condition'], t['phase'])].append(t['tokens']['input'])
        mem[(r['condition'], t['phase'])].append(t['tokens'].get('memory', 0))
print('calibration half, mean input tokens per turn by state (turn-level mean; n = turns)')
print(f"{'condition':13s} {'runs':>5s} " + ''.join(f'{p:>26s}' for p in PH) + f"{'per run total':>15s}")
for c in CONDS:
    cells = []
    for p in PH:
        v = tok[(c, p)]
        cells.append(f"{sum(v)/len(v):8.0f} (n={len(v):5d}, {len(v)/runs[c]:.2f}/run)" if v else f"{'-':>26s}")
    tot = sum(sum(tok[(c, p)]) for p in PH) / runs[c]
    print(f"{c:13s} {runs[c]:5d} " + ''.join(f'{x:>26s}' for x in cells) + f"{tot:15.0f}")
print('\nmean memory-block tokens per turn by state')
for c in CONDS:
    print(f"{c:13s} " + ''.join(f"{(sum(mem[(c,p)])/len(mem[(c,p)]) if mem[(c,p)] else 0):12.0f}" for p in PH))
print('\nper-turn saving vs full by state (%)')
for c in CONDS[1:]:
    print(f"{c:13s} " + ''.join(f"{100*(1-(sum(tok[(c,p)])/len(tok[(c,p)]))/(sum(tok[('full',p)])/len(tok[('full',p)]))):12.1f}" for p in PH))
