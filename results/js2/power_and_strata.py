"""Read-only exploratory analysis for designing a follow-up PRISM-JS protocol (no API calls).

(a) per-task-type fixed sequence on js2 calibration data; mixed policy vs full (in-sample)
(b) stricter calibration margins
(c)/(d) variance decomposition of the test-set success difference and CI / pass-probability projection for more reps
"""
import collections
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from prism_thesis import stats  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8')
B, SEED = 10_000, 20261022
SEQ = [2, 4, 8, 16]


def load(p):
    d = {}
    for line in open(p, encoding='utf-8'):
        r = json.loads(line)
        if r.get('status') != 'infrastructure_error':
            d[r['run_key']] = r
    return list(d.values())


def iv(d, s=100):
    return f'{s * d.estimate:+.2f} [{s * d.low:+.2f}, {s * d.high:+.2f}]'


def mean_tok(rs, c):
    v = [r['input_tokens'] for r in rs if r['condition'] == c]
    return sum(v) / len(v)


cal = load(ROOT / 'results/js2/calib.jsonl')
g = {r['task_id']: r['group_id'] for r in cal}
tt = {r['task_id']: r['task_type_pred'] for r in cal}

print('== (a) fixed sequence per task type on js2 calibration (delta 5pp, control = full of same type)')
star = {}
for sub in ['query', 'modify']:
    rs = [r for r in cal if tt[r['task_id']] == sub]
    best, steps = stats.fixed_sequence(rs, [(l, f'js@{l}') for l in SEQ], 'full', g, 0.05, b=B, seed=SEED)
    star[sub] = best
    print(f'  [{sub}] {len({r["task_id"] for r in rs})} tasks')
    for s in steps:
        sv = stats.relative_saving(rs, s.condition, 'full', g, b=B, seed=SEED)
        print(f'    λ={s.epsilon:g}: diff {iv(s.diff)} {"pass" if s.passed else "FAIL (stop)"}; '
              f'saving {iv(sv).replace("+", "")} %')
    print(f'    λ*_{sub} = {best}')

mixed = []
for r in cal:
    lam = star[tt[r['task_id']]]
    if lam is not None and r['condition'] == f'js@{lam:g}':
        mixed.append({**r, 'condition': 'mixed'})
    elif r['condition'] == 'full':
        mixed.append(r)
d = stats.paired_difference(mixed, 'mixed', 'full', g, b=B, seed=SEED)
sv = stats.relative_saving(mixed, 'mixed', 'full', g, b=B, seed=SEED)
print(f'  mixed policy (query js@{star["query"]}, modify js@{star["modify"]}) vs full, all 203 tasks (IN-SAMPLE): '
      f'diff {iv(d)}; saving {iv(sv).replace("+", "")} %; tokens/run {mean_tok(mixed, "mixed"):.0f} vs {mean_tok(mixed, "full"):.0f}')

print('\n== (b) fixed sequence with stricter calibration margin (all tasks)')
for dcal in [0.025, 0.03]:
    best, steps = stats.fixed_sequence(cal, [(l, f'js@{l}') for l in SEQ], 'full', g, dcal, b=B, seed=SEED)
    print(f'  δ_cal = {100 * dcal:g}pp: ' + '; '.join(f'λ={s.epsilon:g} low {100 * s.diff.low:+.2f} '
                                                    f'{"pass" if s.passed else "FAIL"}' for s in steps)
          + f'  -> λ* = {best}')
    for sub in ['query', 'modify']:
        rs = [r for r in cal if tt[r['task_id']] == sub]
        b2, st2 = stats.fixed_sequence(rs, [(l, f'js@{l}') for l in SEQ], 'full', g, dcal, b=B, seed=SEED)
        print(f'      [{sub}] ' + '; '.join(f'λ={s.epsilon:g} low {100 * s.diff.low:+.2f} '
                                         f'{"pass" if s.passed else "FAIL"}' for s in st2) + f'  -> λ* = {b2}')


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def project(path, treat, label):
    rs = load(path)
    gg = {r['task_id']: r['group_id'] for r in rs}
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rs:
        if r['condition'] in (treat, 'full'):
            acc[r['task_id']][r['condition']].append(float(r['success']))
    tasks = [t for t in acc if acc[t][treat] and acc[t]['full']]
    T = len(tasks)
    dt, wt = [], []
    for t in tasks:
        a, c = acc[t][treat], acc[t]['full']
        pa, pc = sum(a) / len(a), sum(c) / len(c)
        dt.append(pa - pc)
        # unbiased variance of each mean: p(1-p)/(n-1)
        wt.append(pa * (1 - pa) / (len(a) - 1) + pc * (1 - pc) / (len(c) - 1))
    n_reps = round(sum(len(acc[t][treat]) for t in tasks) / T)
    mean_d = sum(dt) / T
    var_total = sum((x - mean_d) ** 2 for x in dt) / (T - 1)
    var_within = sum(wt) / T
    var_between = max(var_total - var_within, 0.0)
    d = stats.paired_difference(rs, treat, 'full', gg, b=B, seed=SEED)
    se_boot = (d.high - d.low) / (2 * 1.96)
    w_term = var_within / T                       # within-task noise in the mean (independent across tasks)
    a_term = max(se_boot ** 2 - w_term, 0.0)      # remaining (between-task, incl. group clustering) part
    print(f'\n== {label}: {treat} − full, {T} tasks, {n_reps} reps/task')
    print(f'  observed diff {iv(d)}  (bootstrap SE {100 * se_boot:.2f}pp, half-width {100 * 1.96 * se_boot:.2f}pp)')
    print(f'  per-task diff variance: total {1e4 * var_total:.1f}, within (binomial) {1e4 * var_within:.1f} '
          f'({100 * var_within / var_total:.0f}%), between {1e4 * var_between:.1f} ({100 * var_between / var_total:.0f}%)  [pp²]')
    print(f'  SE² decomposition of the mean: within {1e4 * w_term:.2f}, between/cluster {1e4 * a_term:.2f}  [pp²]')
    for n in [10, 20, 30, 50, 1000]:
        se = math.sqrt(a_term + w_term * n_reps / n)
        hw = 1.96 * se
        p_pass = phi((d.estimate + 0.05 - 1.96 * se) / se)
        print(f'  reps={n:4d}: projected SE {100 * se:.2f}pp, CI half-width {100 * hw:.2f}pp; '
              f'P(pass δ=5 | true diff = {100 * d.estimate:+.2f}pp) = {p_pass:.2f}; '
              f'P(pass | true diff = 0) = {phi((0.05 - 1.96 * se) / se):.2f}')
    se_inf = math.sqrt(a_term)
    print(f'  floor with infinite reps (between-task only): half-width {100 * 1.96 * se_inf:.2f}pp')


project(ROOT / 'results/js2/test.jsonl', 'js@16', '(c) js2 test set')
project(ROOT / 'results/js_test_analysis/formal_test.jsonl', 'js@8', '(d) original formal test set')
