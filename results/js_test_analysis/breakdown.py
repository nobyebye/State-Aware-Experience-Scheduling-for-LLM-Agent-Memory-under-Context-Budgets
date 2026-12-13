"""Test-set breakdown of js@8 vs phase_switch / full by task type (analysis only, no API calls).

Usage (repo root): python results/js_test_analysis/breakdown.py
Same method as analyze_js_test.py: task-averaged paired diff, task-group cluster bootstrap B=10000, seed 20261022.
Task type: record field task_type_pred (same as analysis/pilot_compare.py).
"""
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from prism_thesis import stats  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent
B, SEED = 10_000, 20261022
C = ['full', 'phase_switch', 'js@8']
PH = ['initial', 'after_error', 'after_success']
R = [json.loads(l) for l in open(HERE / 'formal_test.jsonl', encoding='utf-8')]
R = [r for r in R if r['condition'] in C and r.get('status') != 'infrastructure_error']
group_of = {r['task_id']: r['group_id'] for r in R}
out = []
p = out.append

tt = collections.defaultdict(set)
for r in R:
    tt[r['task_id']].add(r['task_type_pred'])
mixed = [t for t, s in tt.items() if len(s) > 1]
p(f'task_type_pred consistent per task across all runs/conditions: {"yes" if not mixed else "NO, mixed tasks " + str(mixed)}')
ttype = {t: sorted(s)[0] for t, s in tt.items()}


def fmt(d):
    return f'{100 * d.estimate:+.2f} [{100 * d.low:+.2f}, {100 * d.high:+.2f}]'


for sub in ['all', 'query', 'modify']:
    rs = R if sub == 'all' else [r for r in R if ttype[r['task_id']] == sub]
    nt = len({r['task_id'] for r in rs})
    ng = len({group_of[r['task_id']] for r in rs})
    p(f'\n== {sub} tasks: {nt} tasks / {ng} groups')
    p(f"  {'condition':13s} {'runs':>5s} {'success':>8s} {'tok/run':>8s}   tokens per turn: initial / after_error / after_success (turns per run)")
    for c in C:
        cr = [r for r in rs if r['condition'] == c]
        acc = collections.defaultdict(list)
        for r in cr:
            for t in r['turns']:
                acc[t['phase']].append(t['tokens']['input'])
        ptxt = ' / '.join(f"{sum(acc[h]) / len(acc[h]):.0f} ({len(acc[h]) / len(cr):.2f})" if acc[h] else '-' for h in PH)
        p(f"  {c:13s} {len(cr):5d} {100 * sum(x['success'] for x in cr) / len(cr):7.1f}% "
          f"{sum(x['input_tokens'] for x in cr) / len(cr):8.0f}   {ptxt}")
    for x, y in [('js@8', 'full'), ('js@8', 'phase_switch'), ('phase_switch', 'full')]:
        d = stats.paired_difference(rs, x, y, group_of, b=B, seed=SEED)
        p(f'  success diff {x} − {y}: {fmt(d)} pp  ({d.n_tasks} tasks / {d.n_groups} groups)')


def category(r):
    if r['success']:
        return 'success'
    if r['status'] == 'round_limit':
        return 'round limit'
    if r['status'] == 'invalid_action':
        return 'invalid action'
    if r['status'] != 'answered':
        return f"other ({r['status']})"
    phases = [t['phase'] for t in r['turns']]
    first_err = len(phases) > 1 and phases[1] == 'after_error'
    last = phases[-1]
    if last == 'after_success' and not first_err:
        return 'wrong answer after successful SQL'
    if last == 'after_success' and first_err:
        return 'wrong answer after recovering from first-step SQL error'
    if last == 'after_error':
        return 'answered right after an SQL error'
    return 'other answered failure'


CATS = ['wrong answer after successful SQL', 'wrong answer after recovering from first-step SQL error',
        'answered right after an SQL error', 'round limit', 'invalid action', 'other answered failure']
p('\n== failure categories (% of all runs; exclusive; round limit runs are mostly first-step SQL error then another error)')
for sub in ['all', 'query', 'modify']:
    rs = R if sub == 'all' else [r for r in R if ttype[r['task_id']] == sub]
    p(f'  [{sub}]')
    for c in C:
        cr = [r for r in rs if r['condition'] == c]
        cnt = collections.Counter(category(r) for r in cr)
        extra = sorted(set(cnt) - set(CATS) - {'success'})
        p(f"    {c:13s} " + ', '.join(f'{k}: {cnt[k]} ({100 * cnt[k] / len(cr):.1f}%)' for k in CATS + extra))
    for c in C:
        cr = [r for r in rs if r['condition'] == c]
        fe = sum(1 for r in cr if len(r['turns']) > 1 and r['turns'][1]['phase'] == 'after_error')
        p(f'    {c:13s} first-step SQL error rate: {fe} ({100 * fe / len(cr):.1f}%)')

succ = collections.defaultdict(lambda: collections.defaultdict(int))
for r in R:
    succ[r['task_id']][r['condition']] += r['success']
worse = sorted(((succ[t]['js@8'] - succ[t]['phase_switch'], t) for t in succ))
lose = [(d, t) for d, t in worse if d <= -3]
win = [(d, t) for d, t in worse if d >= 3]
p(f'\n== tasks where js@8 succeeds less often than phase_switch by >= 3 of 10 runs: {len(lose)} '
  f"(query {sum(ttype[t] == 'query' for _, t in lose)}, modify {sum(ttype[t] == 'modify' for _, t in lose)})")
for d, t in lose[:15]:
    p(f"  task {t:4d} ({ttype[t]:6s}) js@8 {succ[t]['js@8']}/10  phase_switch {succ[t]['phase_switch']}/10  "
      f"full {succ[t]['full']}/10")
p(f'  (reverse: js@8 better than phase_switch by >= 3 of 10: {len(win)} tasks, '
  f"query {sum(ttype[t] == 'query' for _, t in win)}, modify {sum(ttype[t] == 'modify' for _, t in win)})")

text = '\n'.join(out)
print(text)
(HERE / 'breakdown.txt').write_text(text + '\n', encoding='utf-8')
