"""Re-check the 60 rated items with the current checker (tolerant and strict). Items are matched
to the key by their text; writes routes/results/rating/checker_v2.json."""
import json, sys
sys.path.insert(0, '.')
from routes import planner as P, talk as T
pick = json.load(open('/tmp/pick.json'))
key = {k['item']: k for k in json.load(open('routes/results/rating/key_DO_NOT_OPEN_BEFORE_RATING.json'))}
rows = {r[0]: {'text': r[1]} for r in json.load(open('routes/results/rating/sheet_rows.json'))}
out = {}
for k, it in enumerate(pick, 1):
    item = f"R{k:02d}"
    assert rows[item]['text'].strip() == it['text'].strip(), item        # same item as rated
    q = it['request']; w = 'length' if q.get('optimise') == 'shortest' else 'travel_time'
    if q.get('stops'):
        stops = [q['origin'], *q['stops']] + ([q['destination']] if q.get('destination') else [])
        mode = 'return' if q.get('return_to_start') else ('fixed_end' if q.get('destination') else 'open')
        f = P.plan_trip(q['city'], stops, weight=w, mode=mode, keep_order=q.get('keep_order', False))
    else:
        f = P.plan(q['city'], q['origin'], q['destination'], weight=w, alternatives=q.get('alternatives', 0))
    f = P.facts_for_check(f)
    tol = T.verify_explanation(it['text'], f); st = T.verify_explanation(it['text'], f, strict=True)
    out[item] = dict(checker_v2='accept' if tol['ok'] else 'reject', problems_v2=tol['problems'],
                     strict='accept' if st['ok'] else 'reject', problems_strict=st['problems'],
                     checker_runtime=key[item]['checker'], checker_now=key[item]['checker_now'])
json.dump(out, open('routes/results/rating/checker_v2.json', 'w'), ensure_ascii=False, indent=1)
from collections import Counter
print(Counter((v['checker_now'], v['checker_v2']) for v in out.values()))
print(Counter(v['strict'] for v in out.values()))
