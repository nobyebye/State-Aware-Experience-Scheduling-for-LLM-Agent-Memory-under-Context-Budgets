"""Summarise third-backbone trial runs and apply the pre-set selection rule. Usage: python scripts/bb_trial_summary.py results/pub/bb_trial/*.jsonl"""
import collections
import json
import sys

ORDER = ['qwen-25-7b', 'mistral-small-31-24b', 'gemma-3-12b', 'qwen-25-72b']
res = {}
for p in sys.argv[1:]:
    recs = [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
    s = p.split('/')[-1][:-6]
    n = len(recs)
    if not n:
        continue
    st = collections.Counter(r.get('status') for r in recs)
    succ = sum(bool(r.get('success')) for r in recs) / n
    bad = (st.get('invalid_action', 0) + st.get('infrastructure_error', 0)) / n
    cost = sum(r.get('cost_usd_est') or 0 for r in recs)
    tok = sum(r.get('input_tokens') or 0 for r in recs) / n
    res[s] = (succ, bad)
    print(f'{s:24s} runs {n:3d}  success {100 * succ:5.1f}%  invalid+infra {100 * bad:5.1f}%  '
          f'input tok {tok:6.0f}  cost ${cost:.3f}  status {dict(st)}')
pick = next((s for s in ORDER if s in res and res[s][0] >= 0.45 and res[s][1] <= 0.10), None)
print(f'\nselected backbone (first in order passing success >= 45% and invalid+infra <= 10%): {pick}')
