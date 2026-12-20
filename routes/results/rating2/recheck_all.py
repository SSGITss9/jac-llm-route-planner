"""Re-check every rated and run explanation with the current checker (after the round-2 fixes)
and list every verdict that changed, with the human label where there is one."""
import glob, json, sys
sys.path.insert(0, '.')
from routes import planner as P, talk as T
R1_WRONG = {'R02', 'R15', 'R32', 'R41', 'R50', 'R53', 'R57', 'R58', 'R60'}
R2_WRONG = {'S01', 'S11', 'S15', 'S38', 'S40', 'S41', 'S52'}
cache = {}
def facts(q, key):
    if key not in cache:
        w = 'length' if q.get('optimise') == 'shortest' else 'travel_time'
        if q.get('stops'):
            st = [q['origin'], *q['stops']] + ([q['destination']] if q.get('destination') else [])
            mode = 'return' if q.get('return_to_start') else ('fixed_end' if q.get('destination') else 'open')
            f = P.plan_trip(q['city'], st, weight=w, mode=mode, keep_order=q.get('keep_order', False))
        else:
            f = P.plan(q['city'], q['origin'], q['destination'], weight=w, alternatives=q.get('alternatives', 0))
        cache[key] = P.facts_for_check(f)
    return cache[key]
changes = []
# round 1: texts from its sheet, requests found in the earlier (pre-2.5) run files
rows1 = {r[0]: r[1].strip() for r in json.load(open('routes/results/rating/sheet_rows.json'))}
req_by_text = {}
for path in glob.glob('routes/results/talk_eval_*.jsonl'):
    if 'explain-gold' in path:
        continue
    for r in map(json.loads, open(path)):
        for a in r.get('attempts') or []:
            req_by_text.setdefault(a['text'].strip(), r['request'])
v2 = json.load(open('routes/results/rating/checker_v2.json'))
for iid, text in rows1.items():
    q = req_by_text[text]
    v = T.verify_explanation(text, facts(q, ('r1', json.dumps(q, sort_keys=True))))
    new = 'accept' if v['ok'] else 'reject'
    if new != v2[iid]['checker_v2']:
        changes.append((iid, v2[iid]['checker_v2'], new, 'wrong' if iid in R1_WRONG else 'correct', v['problems']))
# round 2 and the runs
key2 = {k['item']: k for k in json.load(open('routes/results/rating2/key_DO_NOT_OPEN_BEFORE_RATING.json'))}
by_run = {(k['file'], k['run_id']): k['item'] for k in key2.values()}
n = 0
for path in sorted(glob.glob('routes/results/talk_eval_*explain-gold-x3.jsonl')):
    for r in map(json.loads, open(path)):
        if not r.get('attempts'):
            continue
        f = facts(r['request'], (path.split('holdout')[0] != path, r['case']))
        for a in r['attempts']:
            n += 1
            old = T.verify_explanation.__wrapped__ if hasattr(T.verify_explanation, '__wrapped__') else None
            v = T.verify_explanation(a['text'], f)
            item = by_run.get((path.split('/')[-1], r['id'])) if a['attempt'] == 'model' else None
            label = ('wrong' if item in R2_WRONG else 'correct') if item else 'unrated'
            was = 'accept' if not a['problems'] else 'reject'
            # compare with the checker frozen before round 2 where known, else with the run
            if item:
                was = key2[item]['checker_now']
            if (v['ok']) != (was == 'accept'):
                changes.append((item or f"{path.split('talk_eval_')[1][:30]}:{r['id']}:{a['attempt']}", was,
                                'accept' if v['ok'] else 'reject', label, v['problems']))
print('run attempts checked', n)
for c in changes:
    print(c[0], c[1], '->', c[2], '| human:', c[3], '|', '; '.join(c[4])[:140])
