"""Round 2 of the 2.5 rating: out-of-sample test of the checker as frozen on 2026-12-15.

Items: first-try explanations from the three 3x runs (Gemma 4 12B, Gemma 4 26B think-off,
qwen3.6-27b). All first tries the current checker rejects, all that were rejected when they ran
but pass now, and a random sample (seed 2026) of 30 that passed both, spread over the models.
Duplicated texts are kept once. Writes sheet_rows.json (blind) and key_DO_NOT_OPEN_BEFORE_RATING.json."""
import glob, json, random, sys
sys.path.insert(0, '.')
from routes import planner as P, talk as T

def seq(steps):
    out = []
    for st in steps or []:
        n = st.get('road') or st.get('name')
        if n and (not out or out[-1] != n):
            out.append(n)
    return ', '.join(out)

def show(f, mode):
    if f.get('trip'):
        legs = ' | '.join(f"{i+1}. {L['from']} → {L['to']}: {L['distance_km']:.2f} km, {L['travel_time_min']:.1f} min; roads in order: {seq(L.get('steps'))}"
                          for i, L in enumerate(f['legs']))
        return (f"TRIP ({f['optimised_for']}, mode {mode}{', order kept' if f['keep_order'] else ''}). Total {f['distance_km']:.2f} km, "
                f"{f['travel_time_min']:.1f} min. Visiting order: {' → '.join(f['stops_in_order'])}. Legs: {legs}. "
                f"Saving vs given order: {f['saving_vs_given_order_pct']}%.")
    roads = '; '.join(f"{r['road']} ({r['length_m']/1000:.2f} km)" for r in f.get('main_roads') or [])
    alts = ('' if not f.get('alternatives') else ' Alternatives: ' + '; '.join('%.2f km / %.1f min' % (a['distance_km'], a['travel_time_min']) for a in f['alternatives']) + '.')
    return (f"ROUTE ({f.get('optimised_for')}). From {f['origin']['label']} to {f['destination']['label']}. {f['distance_km']:.2f} km, "
            f"{f['travel_time_min']:.1f} min. Main roads (longest first): {roads}. All roads in driving order: {seq(f.get('steps'))}.{alts}")

cache, items, seen = {}, [], set()
models = {'openai_google_gemma-4-12b': 'Gemma 4 12B', 'ollama_chat_gemma4_26b_think-off': 'Gemma 4 26B', 'openai_qwen_qwen3.6-27b': 'qwen3.6-27b'}
for tag, model in models.items():
    for path in sorted(glob.glob(f'routes/results/talk_eval_*{tag}_explain-gold-x3.jsonl')):
        for r in map(json.loads, open(path)):
            if not r.get('attempts'):
                continue
            text = r['attempts'][0]['text'].strip()
            if not text or text in seen:
                continue
            seen.add(text)
            q = r['request']; key = (path.split('holdout')[0] != path, r['case'])
            if key not in cache:
                w = 'length' if q.get('optimise') == 'shortest' else 'travel_time'
                if q.get('stops'):
                    stops = [q['origin'], *q['stops']] + ([q['destination']] if q.get('destination') else [])
                    mode = 'return' if q.get('return_to_start') else ('fixed_end' if q.get('destination') else 'open')
                    f = P.plan_trip(q['city'], stops, weight=w, mode=mode, keep_order=q.get('keep_order', False))
                else:
                    mode = ''
                    f = P.plan(q['city'], q['origin'], q['destination'], weight=w, alternatives=q.get('alternatives', 0))
                cache[key] = (P.facts_for_check(f), mode)
            f, mode = cache[key]
            now = T.verify_explanation(text, f)
            items.append(dict(text=text, facts=show(f, mode), warnings=' '.join(f.get('warnings') or []) or '—',
                              model=model, run_id=r['id'], file=path.split('/')[-1],
                              as_run='accept' if not r['attempts'][0]['problems'] else 'reject',
                              as_run_problems=r['attempts'][0]['problems'],
                              checker_now='accept' if now['ok'] else 'reject', problems_now=now['problems']))
rej_now = [i for i in items if i['checker_now'] == 'reject']
fixed = [i for i in items if i['checker_now'] == 'accept' and i['as_run'] == 'reject']
both = [i for i in items if i['checker_now'] == 'accept' and i['as_run'] == 'accept']
rng = random.Random(2026)
pick = []
for m in models.values():                     # 10 per model from the pass-both group
    pool = [i for i in both if i['model'] == m]
    pick += rng.sample(pool, min(10, len(pool)))
sel = rej_now + fixed + pick
rng.shuffle(sel)
rows, key = [], []
for k, it in enumerate(sel, 1):
    iid = f"S{k:02d}"
    rows.append([iid, it['text'], it['facts'], it['warnings']])
    key.append(dict(item=iid, **{x: it[x] for x in ('model', 'run_id', 'file', 'as_run', 'as_run_problems', 'checker_now', 'problems_now')},
                    group='rejected_now' if it in rej_now else ('rejected_as_run_only' if it in fixed else 'accepted_sample')))
json.dump(rows, open('routes/results/rating2/sheet_rows.json', 'w'), ensure_ascii=False, indent=1)
json.dump(key, open('routes/results/rating2/key_DO_NOT_OPEN_BEFORE_RATING.json', 'w'), ensure_ascii=False, indent=1)
print('unique first tries', len(items), '| rejected now', len(rej_now), '| rejected as run only', len(fixed), '| sampled', len(pick), '| total', len(sel))
