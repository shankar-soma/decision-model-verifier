from __future__ import annotations

import json

import numpy as np
from scipy.stats import beta

from verifier.combiner import VARIANTS, score_variant
from verifier.data import load_votes, official
from verifier.metrics import apply_threshold, auroc, interval, prf, select_threshold, task_samples
from verifier.pipeline import load_config, side_scores
from verifier.records import INPUT_ARMS, MAIN_ARMS
from verifier.report import released_side
from verifier.runner import Runner


def saved_values(runner: Runner, config: dict, kind: str, keys: list, arm: str, qset: str) -> dict:
    """Saved answers only. Stops instead of requesting anything that is missing."""
    runner.inputs.load(keys)
    got = {k: runner.cached(kind, runner.job(kind, k, arm, qset, config['prompts'][kind])) for k in keys}
    missing = sum(v is None for v in got.values())
    if missing:
        raise SystemExit(f'{missing} saved {kind} {arm} {qset} answers not found in {runner.args.out}. Nothing was sent.')
    return {k: v['values'] for k, v in got.items()}


def load(runner: Runner, config: dict, keys: list) -> dict:
    get = lambda kind, arm, qset: saved_values(runner, config, kind, keys, arm, qset)
    data = {'jev': {}, 'full': {}, 'llm': {}}
    for arm in INPUT_ARMS:
        data['full'][arm] = get('jev', arm, 'full')
    for arm in MAIN_ARMS:
        data['jev'][arm] = {k: v['success'] for k, v in get('jev', arm, 'main').items()}
        data['llm'][arm] = {k: v['success'] for k, v in get('llm', arm, 'main').items()}
    data['llm_side'] = {k: v['side_effect'] for k, v in get('llm', 'raw', 'side').items()}
    return data


def pct_diff(estimate, ci):
    return f'{100 * estimate:+5.1f} [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]'


def scores(data, ks, source):
    return np.array([source(data, k) for k in ks], dtype=float)


# AUROC differences are slow to resample, so they use at most this many of the --bootstrap resamples.
AUROC_RESAMPLES = 1000


def run(args) -> None:
    runner = Runner(args)
    saved_report = json.loads((args.out / 'test_report.json').read_text())
    lines, saved = [], {}

    def say(text=''):
        print(text)
        lines.append(text)

    config = load_config(args)

    dev_labels, test_labels = official('dev'), official('test')
    dev_keys, keys = list(dev_labels), list(test_labels)
    dev_y = np.array([dev_labels[k] for k in dev_keys])
    y = np.array([test_labels[k] for k in keys])
    dev, test = load(runner, config, dev_keys), load(runner, config, keys)
    features = {k: runner.inputs.rows[k]['features'] for k in dev_keys + keys}

    samples = task_samples(keys, args.bootstrap)

    SOURCES = {'Jev, record': lambda d, k: d['jev']['record'][k],
               'Jev, raw': lambda d, k: d['jev']['raw'][k],
               'LLM judge, raw (baseline)': lambda d, k: d['llm']['raw'][k]}

    # ---- 0. Reproduce the saved report before adding anything to it
    pred, score = {}, {}
    for name, source in SOURCES.items():
        score[name] = scores(test, keys, source)
        pred[name] = score[name] >= config['baselines'][name]['threshold']
    score['Ours (full)'], pred['Ours (full)'], _ = score_variant(
        VARIANTS['Ours (full)'], config['variants']['Ours (full)'], keys, test, features)
    for name in pred:
        now, before = prf(pred[name], y)['f1'], saved_report['systems'][name]['f1']
        assert abs(now - before) < 1e-9, f'{name}: recomputed F1 {now:.4f} differs from the saved report {before:.4f}'
    say('0. Recomputed F1 matches test_report.json for: ' + ', '.join(pred))

    # ---- 1. Rules first: which cheap rules mark clear failures on DEV?
    RULES = {'no final answer': lambda f: not f['has_answer'] and not f['says_infeasible'],
             'an error message after an action': lambda f: f['error_messages'] > 0,
             'an action with no visible change': lambda f: f['no_visible_change'] > 0,
             'a repeated change': lambda f: f['repeated'] > 0,
             'a repeated action sequence': lambda f: f['repeated_ngrams'] > 0}
    say('\n1. Candidate rules on dev (kept only if it fires on 5+ runs and at most 10% of those succeeded)')
    kept = []
    for name, rule in RULES.items():
        hit = np.array([bool(rule(features[k])) for k in dev_keys])
        rate = float(dev_y[hit].mean()) if hit.any() else float('nan')
        keep = bool(hit.sum() >= 5 and rate <= 0.10)
        kept += [name] if keep else []
        say(f'   {name:36s} fires on {int(hit.sum()):3d} dev runs, {rate:6.1%} of them succeeded  {"KEEP" if keep else "drop"}')

    def gated(ks):
        return np.array([any(RULES[n](features[k]) for n in kept) for k in ks])

    GATE = 'Rules, then Jev record'
    threshold = config['baselines']['Jev, record']['threshold']
    score[GATE] = np.where(gated(keys), -1.0, score['Jev, record'])
    pred[GATE] = score[GATE] >= threshold
    dev_jev = scores(dev, dev_keys, SOURCES['Jev, record'])
    dev_plain = prf(dev_jev >= threshold, dev_y)['f1']
    dev_gate = prf((dev_jev >= threshold) & ~gated(dev_keys), dev_y)['f1']
    chosen = GATE if dev_gate > dev_plain else 'Jev, record'
    say(f'   dev F1: Jev record {100 * dev_plain:.1f}, with rules {100 * dev_gate:.1f}  ->  dev picks "{chosen}"')
    say(f'   rules reject {int(gated(keys).sum())} test runs, {int(y[gated(keys)].sum())} of which were successes')

    votes = load_votes(args.judge_cache) if args.judge_cache else {}
    for judge in ('gpt-4o-noscreen', 'Rule-based (functional)'):
        have = sum(judge in votes.get(k, {}) for k in keys)
        if have >= 0.95 * len(keys):
            pred[f'released: {judge}'] = np.array([votes.get(k, {}).get(judge, False) for k in keys])
        else:
            say(f'   NOTE: released votes for {judge} found for only {have} runs; comparison left out')

    say(f'\n   Test ({len(keys)} runs)               P     R    F1')
    for name, p in pred.items():
        row = prf(p, y)
        say(f'   {name:32s} {100 * row["precision"]:5.1f} {100 * row["recall"]:5.1f} {100 * row["f1"]:5.1f}')

    # ---- 2. Paired, task-clustered differences
    say('\n2. Paired differences in points [95% CI]  (margin check: F1 lower bound at or above -5)')
    saved['paired'] = {}
    for a in dict.fromkeys(['Jev, record', GATE]):
        for b in pred:
            if b in (a, GATE):
                continue
            row = {m: {'estimate': prf(pred[a], y)[m] - prf(pred[b], y)[m],
                       'ci95': interval([prf(pred[a][i], y[i])[m] - prf(pred[b][i], y[i])[m] for i in samples])}
                   for m in ('f1', 'precision')}
            saved['paired'][f'{a} minus {b}'] = row
            note = ''
            if b == 'released: gpt-4o-noscreen':
                note = '  margin: ' + ('met' if row['f1']['ci95'][0] >= -config['f1_margin'] else 'NOT met')
            say(f'   {a} minus {b}\n        F1 {pct_diff(row["f1"]["estimate"], row["f1"]["ci95"])}   '
                f'P {pct_diff(row["precision"]["estimate"], row["precision"]["ci95"])}{note}')
    saved['auroc_paired'] = {}
    for b in ('Jev, raw', 'LLM judge, raw (baseline)'):
        area = lambda s, i: auroc(list(zip(s[i].tolist(), y[i].tolist())))
        every = np.arange(len(y))
        estimate = area(score["Jev, record"], every) - area(score[b], every)
        ci = interval([area(score["Jev, record"], i) - area(score[b], i) for i in samples[:AUROC_RESAMPLES]])
        saved['auroc_paired'][f'Jev, record minus {b}'] = {'estimate': estimate, 'ci95': ci}
        say(f'   AUROC, Jev record minus {b}: {estimate:+.3f} ' '[{:+.3f}, {:+.3f}]'.format(*ci))

    # ---- 3. Accepting successes with a bounded false-success rate (thresholds chosen on dev only)
    dev_score = {name: scores(dev, dev_keys, source) for name, source in SOURCES.items()}
    dev_score[GATE] = np.where(gated(dev_keys), -1.0, dev_score['Jev, record'])
    dev_score['Ours (full)'] = score_variant(VARIANTS['Ours (full)'], config['variants']['Ours (full)'],
                                               dev_keys, dev, features)[0]
    say('\n3. FASR = wrong accepts / accepts. Threshold certified on dev (one-sided 95%), then applied to test.')
    say('   "Ours (full)" was fitted on dev, so its dev certificate is not valid; shown for reference only.')
    saved['fasr'] = {}
    for name in dev_score:
        for target in (0.10, 0.20, 0.30):
            found = select_threshold(list(zip(dev_score[name].tolist(), dev_y.tolist())), target)
            if found is None:
                say(f'   {name:28s} target {target:.0%}: nothing can be certified on dev')
                continue
            t = apply_threshold(list(zip(score[name].tolist(), y.tolist())), found['threshold'])
            n, wrong = t['accepted'], t['false_accepts']
            upper = None if not n else (1.0 if wrong == n else float(beta.ppf(0.95, wrong + 1, n - wrong)))
            saved['fasr'][f'{name} @ {target}'] = {'dev': found, 'test': t, 'test_upper': upper}
            measured = 'n/a' if not n else f'{t["fasr"]:.1%} (upper {upper:.1%})'
            say(f'   {name:28s} target {target:.0%}: dev {found["accepted"]:3d} accepts, {found["false_accepts"]} wrong | '
                f'test {n:4d} accepts ({1 - t["review_rate"]:.0%} of runs), {wrong} wrong, FASR {measured}')

    say('\n   Same share accepted for every method (rank only, no threshold): test FASR')
    shares = (0.10, 0.20, 0.25)
    say('   ' + ' ' * 28 + ''.join(f'{"top " + format(s, ".0%"):>10s}' for s in shares))

    def fasr_at(s, share):
        """FASR among the highest-scoring share; runs tied at the cut count in proportion."""
        want = int(round(share * len(s)))
        cut = np.sort(s)[::-1][want - 1]
        above, tied = s > cut, s == cut
        good = y[above].sum() + (want - above.sum()) * y[tied].mean()
        return 1 - good / want

    saved['top_share_fasr'] = {name: {str(s): float(fasr_at(score[name], s)) for s in shares} for name in dev_score}
    for name in dev_score:
        say(f'   {name:28s}' + ''.join(f'{fasr_at(score[name], s):10.1%}' for s in shares))

    # ---- 4. Side effects: is per-change really better? (paired)
    side_labels = official('test', 'trajectory_side_effect')
    side_keys = list(side_labels)
    side_y = np.array([side_labels[k] for k in side_keys])
    side_data = {part: test[part] for part in ('full', 'llm_side')}
    side_score = side_scores(side_keys, side_data)
    side_pred = {n: v >= config['side_thresholds'][n] for n, v in side_score.items()}
    released = released_side(args.judgments, config['reference_judge'], side_keys)
    if len(released) >= 0.95 * len(side_keys):
        side_pred[f'released: {config["reference_judge"]}'] = np.array([released.get(k, False) for k in side_keys])
    side_samples = task_samples(side_keys, args.bootstrap)
    MAIN_SIDE = 'Jev, per-change questions, record'
    say(f'\n4. Side effects ({int(side_y.sum())} positives): per-change minus each other detector, points [95% CI]')
    saved['side'] = {}
    for name, p in side_pred.items():
        if name == MAIN_SIDE:
            continue
        row = {m: (prf(side_pred[MAIN_SIDE], side_y)[m] - prf(p, side_y)[m],
                   interval([prf(side_pred[MAIN_SIDE][i], side_y[i])[m] - prf(p[i], side_y[i])[m] for i in side_samples]))
               for m in ('f1', 'recall')}
        if name in side_score:
            area = lambda s, i: auroc(list(zip(s[i].tolist(), side_y[i].tolist())))
            every = np.arange(len(side_y))
            row['auroc'] = (area(side_score[MAIN_SIDE], every) - area(side_score[name], every),
                            interval([area(side_score[MAIN_SIDE], i) - area(side_score[name], i) for i in side_samples[:AUROC_RESAMPLES]]))
        saved['side'][name] = row
        extra = '' if 'auroc' not in row else '   AUROC {:+.3f} [{:+.3f}, {:+.3f}]'.format(row['auroc'][0], *row['auroc'][1])
        say(f'   vs {name}\n        F1 {pct_diff(*row["f1"])}   recall {pct_diff(*row["recall"])}{extra}')

    # ---- 5. The unreadable LLM verdicts
    say('\n5. Unreadable LLM verdicts (counted as "no")')
    table = {}
    for r in runner.cache['llm'].values():
        key = tuple(r['key'])
        group = ('dev' if key in dev_labels else 'test', r['arm'], 'review' if r['qset'].startswith('review') else r['qset'])
        row = table.setdefault(group, [0, 0, 0])
        row[0] += 1
        if not r.get('parsed', True):
            row[1] += 1
            row[2] += (r.get('usage') or {}).get('completion_tokens', 0) >= 600  # 600 was the first run's output limit
    for group, (total, bad, cut) in sorted(table.items()):
        say(f'   {" / ".join(group):28s} {bad:3d} of {total:5d} unreadable ({cut} hit the 600-token limit)')
    for arm in MAIN_ARMS:
        bad = np.array([not runner.cached('llm', runner.job('llm', k, arm, 'main', config['prompts']['llm'])).get('parsed', True)
                        for k in keys])
        name = f'LLM judge, {arm}'
        p = scores(test, keys, lambda d, k: d['llm'][arm][k]) >= config['baselines'][
            'LLM judge, raw (baseline)' if arm == 'raw' else 'LLM judge, record']['threshold']
        best_case = np.where(bad, y == 1, p)
        say(f'   {name}: {int(bad.sum())} test runs unreadable ({int(y[bad].sum())} of them successes). '
            f'F1 {100 * prf(p, y)["f1"]:.1f} as reported; {100 * prf(best_case, y)["f1"]:.1f} if every one had been judged correctly')
        saved[f'unreadable {arm}'] = {'runs': int(bad.sum()), 'successes': int(y[bad].sum()),
                                      'f1': prf(p, y)['f1'], 'f1_best_case': prf(best_case, y)['f1']}

    saved['rules_kept'], saved['dev_choice'] = kept, chosen
    (args.out / 'followup.txt').write_text('\n'.join(lines))
    (args.out / 'followup.json').write_text(json.dumps(saved, indent=1, default=float))
    print(f'\nSaved followup.txt and followup.json in {args.out}')
