"""PRISM-JS test-set analysis (analysis only, no API calls).

Usage (from repo root):
    python results/js_test_analysis/analyze_js_test.py --runs results/js_test_analysis/formal_test.jsonl \
        --out results/js_test_analysis

Uses src/prism_thesis/stats.py: task-weighted paired differences, task-group cluster bootstrap
(B=10000, seed 20261022), two-sided 95% percentile intervals, non-inferiority margin delta = 5pp.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from prism_thesis import stats  # noqa: E402

B, SEED, DELTA = 10_000, 20261022, 0.05
EXPECTED = 1140
ORDER = ['full', 'js-ref', 'phase_switch', 'prism@8', 'js@8']


def load(path):
    out, infra, dup = {}, 0, 0
    with open(path, encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r.get('status') == 'infrastructure_error':
                infra += 1
                continue
            if r['run_key'] in out:
                dup += 1
            out[r['run_key']] = r
    return list(out.values()), infra, dup


def iv(d, scale=100, fmt='{:+.2f}'):
    return f"{fmt.format(scale * d.estimate)} [{fmt.format(scale * d.low)}, {fmt.format(scale * d.high)}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--treatment', default='js@8')
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    recs, infra, dup = load(a.runs)
    group_of = {r['task_id']: r['group_id'] for r in recs}
    by = collections.defaultdict(list)
    for r in recs:
        by[r['condition']].append(r)
    conds = [c for c in ORDER if c in by] + sorted(set(by) - set(ORDER))
    T = a.treatment
    res = {'meta': {'runs_file': str(a.runs), 'n_records': len(recs), 'infrastructure_errors_dropped': infra,
                    'duplicate_run_keys': dup, 'n_tasks': len({r['task_id'] for r in recs}),
                    'n_groups': len(set(group_of.values())), 'bootstrap': B, 'seed': SEED, 'delta_pp': 100 * DELTA}}
    lines = []
    p = lines.append
    p(f"records {len(recs)} (infra errors dropped {infra}, duplicate run_keys {dup}); "
      f"{res['meta']['n_tasks']} tasks / {res['meta']['n_groups']} groups")

    # 1. counts
    p('\n== 1. record counts per condition (expected %d each)' % EXPECTED)
    res['counts'] = {}
    for c in conds:
        n, nt = len(by[c]), len({r['task_id'] for r in by[c]})
        reps = collections.Counter(r['task_id'] for r in by[c])
        ok = n == EXPECTED
        res['counts'][c] = {'records': n, 'tasks': nt, 'min_reps': min(reps.values()), 'max_reps': max(reps.values()),
                            'ok': ok}
        p(f"  {c:14s} {n:5d} records, {nt} tasks, reps/task {min(reps.values())}-{max(reps.values())}  "
          f"{'OK' if ok else 'MISMATCH'}")

    # 2. per-condition summary
    p('\n== 2. per-condition summary (task-weighted, cluster-bootstrap 95% CI)')
    p(f"  {'condition':14s} {'success %':>24s} {'mean input tok':>26s} {'saving vs full %':>24s}")
    res['summary'] = {}
    for c in conds:
        s = stats.cluster_bootstrap(stats.per_task_mean(recs, c), group_of, b=B, seed=SEED)
        t = stats.cluster_bootstrap(stats.per_task_mean(recs, c, 'input_tokens'), group_of, b=B, seed=SEED)
        sv = None if c == 'full' else stats.relative_saving(recs, c, 'full', group_of, b=B, seed=SEED)
        raw = 100 * sum(r['success'] for r in by[c]) / len(by[c])
        res['summary'][c] = {'success': s.as_dict(), 'success_raw_pct': raw, 'input_tokens': t.as_dict(),
                             'saving_vs_full': sv.as_dict() if sv else None}
        p(f"  {c:14s} {iv(s, fmt='{:.1f}'):>24s} {iv(t, 1, '{:.0f}'):>26s} "
          f"{(iv(sv, fmt='{:.1f}') if sv else '-'):>24s}")

    # 3. paired success differences
    p(f'\n== 3. paired success difference (row − col, pp), non-inferiority margin −{100 * DELTA:g}pp')
    pairs = [(c, 'full') for c in conds if c != 'full'] + [(T, c) for c in conds if c not in ('full', T)]
    res['success_diff'] = []
    for x, y in pairs:
        d = stats.paired_difference(recs, x, y, group_of, b=B, seed=SEED)
        ni = stats.noninferior(d, DELTA)
        sup = d.low > 0
        res['success_diff'].append({'treatment': x, 'control': y, **d.as_dict(), 'noninferior': ni,
                                    'superior': sup})
        p(f"  {x:13s} vs {y:13s} {iv(d):>26s}  {'non-inferior' if ni else 'NOT shown non-inferior'}"
          f"{'  (CI excludes 0: superior)' if sup else ''}")

    # 4. paired token differences
    p(f'\n== 4. paired per-task input-token difference ({T} − other)')
    res['token_diff'] = []
    for y in [c for c in conds if c != T]:
        d = stats.paired_difference(recs, T, y, group_of, key='input_tokens', b=B, seed=SEED)
        rel = stats.relative_saving(recs, T, y, group_of, b=B, seed=SEED)
        res['token_diff'].append({'treatment': T, 'control': y, 'abs': d.as_dict(), 'relative_saving': rel.as_dict()})
        p(f"  {T} vs {y:13s} abs {iv(d, 1, '{:+.0f}'):>22s} tok/run   "
          f"relative saving {iv(rel, fmt='{:.1f}'):>22s} %")

    # 5. sensitivity: group weighting
    p('\n== 5. sensitivity: group-weighted success difference')
    res['group_weighted'] = []
    for x, y in pairs:
        d = stats.paired_difference(recs, x, y, group_of, b=B, seed=SEED, weighting='group')
        res['group_weighted'].append({'treatment': x, 'control': y, **d.as_dict(),
                                      'noninferior': stats.noninferior(d, DELTA)})
        p(f"  {x:13s} vs {y:13s} {iv(d):>26s}  {'non-inferior' if stats.noninferior(d, DELTA) else 'NOT shown'}")

    # 6. status breakdown
    p('\n== 6. run status breakdown (% of runs)')
    res['status'] = {}
    allst = sorted({r['status'] for r in recs})
    p('  ' + f"{'condition':14s}" + ''.join(f'{s[:14]:>15s}' for s in allst))
    for c in conds:
        cnt = collections.Counter(r['status'] for r in by[c])
        res['status'][c] = dict(cnt)
        p('  ' + f'{c:14s}' + ''.join(f'{100 * cnt[s] / len(by[c]):15.1f}' for s in allst))

    text = '\n'.join(lines)
    print(text)
    (out / 'js_test_analysis.txt').write_text(text + '\n', encoding='utf-8')
    (out / 'js_test_analysis.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')

    # 7. scatter
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=200)
    colors = {'full': '#6b6b6b', 'js-ref': '#8c6bb1', 'phase_switch': '#e08214', 'prism@8': '#2c7fb8',
              'js@8': '#d7301f'}
    for c in conds:
        s, t = res['summary'][c]['success'], res['summary'][c]['input_tokens']
        ax.errorbar(t['estimate'], 100 * s['estimate'],
                    xerr=[[t['estimate'] - t['low']], [t['high'] - t['estimate']]],
                    yerr=[[100 * (s['estimate'] - s['low'])], [100 * (s['high'] - s['estimate'])]],
                    fmt='o', ms=7, capsize=3, color=colors.get(c, 'k'), label=c)
        ax.annotate(c, (t['estimate'], 100 * s['estimate']), textcoords='offset points',
                    xytext=(-7, 5) if c == 'prism@8' else (7, 5), ha='right' if c == 'prism@8' else 'left', fontsize=8)
    f = res['summary']['full']['success']['estimate'] * 100
    ax.axhline(f - 100 * DELTA, ls='--', lw=0.8, color='#999999')
    ax.text(ax.get_xlim()[1], f - 100 * DELTA, f' full − {100 * DELTA:g}pp', va='center', ha='right', fontsize=7,
            color='#777777', backgroundcolor='white')
    ax.set_xlabel('Mean input tokens per run')
    ax.set_ylabel('Success rate (%)')
    ax.set_title('Test set: success vs. input tokens (95% cluster-bootstrap CI)', fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / 'js_test_scatter.png')
    print(f"\nwrote {out / 'js_test_analysis.txt'}, .json, js_test_scatter.png")


if __name__ == '__main__':
    main()
