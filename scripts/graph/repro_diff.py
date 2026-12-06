import json, sys
from pathlib import Path
sys.path.insert(0, '.')
from verifier.reproduce import differences
R = Path('outputs/reproduce_20261206_100603')
pairs = [('results/main/test_report.json', R/'main/test_report.json'),
         ('results/main/followup.json', R/'main/followup.json'),
         ('results/per_change/qwen_per_change.json', R/'per_change/qwen_per_change.json'),
         ('results/main/folds.json', R/'main/folds.json'),
         ('results/main/config.json', R/'main/config.json')]
for p, r in pairs:
    c, w, a = differences(json.loads(Path(p).read_text()), json.loads(Path(r).read_text()), 1e-3)
    print(p, c, len(w), len(a))
    for x in a: print('   absent', x)
    # rebuilt keys not in published
    def extra(pub, reb, path=''):
        out=[]
        if isinstance(pub, dict) and isinstance(reb, dict):
            for k in reb:
                if k not in pub: out.append(f'{path}/{k}')
                else: out += extra(pub[k], reb[k], f'{path}/{k}')
        return out
    for x in extra(json.loads(Path(p).read_text()), json.loads(Path(r).read_text())): print('   extra', x)
    if 'test_report' in p or 'qwen' in p or 'followup' in p:
        for x in w: print('   diff', x)
