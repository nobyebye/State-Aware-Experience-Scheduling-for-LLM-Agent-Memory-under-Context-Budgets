"""Write configs/bb_<slug>.json for a new backbone model (third-backbone experiment). No paid calls.

Usage (on the VM, needs network to openrouter.ai; no API key needed):
    python scripts/make_backbone_config.py --model qwen/qwen-2.5-7b-instruct

The config is configs/transfer_70b.json with only the model, the pinned provider, the price and the PRISM-JS table
path changed. The provider is DeepInfra when it serves the model (as for the Llama runs), otherwise the cheapest
provider listed by OpenRouter; fallbacks stay disabled so every run uses the same provider. Exits with status 2 when
the model is not available.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read().decode('utf-8'))


def slug(model):
    return model.split('/')[-1].replace('.', '').replace('-instruct', '').replace('-it', '')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--provider', help='force a provider name instead of choosing')
    a = ap.parse_args()
    try:
        eps = get(f'https://openrouter.ai/api/v1/models/{a.model}/endpoints')['data']['endpoints']
    except Exception as e:  # noqa: BLE001
        print(f'{a.model}: not available ({e})')
        return 2
    rows = []
    for e in eps:
        p = e.get('pricing') or {}
        try:
            rows.append((e.get('provider_name') or e.get('name'), float(p['prompt']) * 1e6, float(p['completion']) * 1e6))
        except (KeyError, TypeError, ValueError):
            continue
    if not rows:
        print(f'{a.model}: no priced endpoints')
        return 2
    for r in rows:
        print(f'  provider {r[0]:20s} input ${r[1]:.3f}/Mtok output ${r[2]:.3f}/Mtok')
    if a.provider:
        pick = next((r for r in rows if r[0] == a.provider), None)
    else:
        pick = next((r for r in rows if r[0] == 'DeepInfra'), None) or min(rows, key=lambda r: r[1] + r[2])
    if pick is None:
        print(f'{a.model}: provider {a.provider} not found')
        return 2
    s = slug(a.model)
    cfg = json.loads((ROOT / 'configs' / 'transfer_70b.json').read_text(encoding='utf-8'),
                     object_pairs_hook=collections.OrderedDict)
    cfg['_说明'] = (f'第三个主干模型实验（预先登记，见 docs/第三主干模型确认实验_预先登记.md）：主干模型 {a.model}，'
                  f'服务商固定为 {pick[0]}，其余与 transfer_70b.json 相同；PRISM-JS 表为本模型自己的搜索与赛选结果。')
    cfg['model']['model'] = a.model
    cfg['model']['extra_body'] = {'provider': {'order': [pick[0]], 'allow_fallbacks': False}}
    cfg['price_usd_per_mtok'] = {'input': round(pick[1], 4), 'output': round(pick[2], 4)}
    cfg['prism']['js_table'] = f'results/pub/bb_{s}/js_table.json'
    out = ROOT / 'configs' / f'bb_{s}.json'
    out.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'{a.model}: provider {pick[0]}, wrote {out.relative_to(ROOT)} (slug {s})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
