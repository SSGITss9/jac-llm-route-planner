import json,sys
sys.path.insert(0,'.')
from routes import planner as P, talk as T
d=json.load(open('/tmp/items_facts.json'))
for it in d:
    q=it['request']; w='length' if q.get('optimise')=='shortest' else 'travel_time'
    if q.get('stops'):
        stops=[q['origin'],*q['stops']]+([q['destination']] if q.get('destination') else [])
        mode='return' if q.get('return_to_start') else ('fixed_end' if q.get('destination') else 'open')
        f=P.plan_trip(q['city'],stops,weight=w,mode=mode,keep_order=q.get('keep_order',False))
    else:
        f=P.plan(q['city'],q['origin'],q['destination'],weight=w,alternatives=q.get('alternatives',0))
    v=T.verify_explanation(it['text'],P.facts_for_check(f))
    it['checker_now']='accept' if v['ok'] else 'reject'; it['problems_now']=v.get('problems',[])
json.dump(d,open('/tmp/items_facts.json','w'),ensure_ascii=False,indent=1)
from collections import Counter
print(Counter((x['checker'],x['checker_now']) for x in d))
for x in d:
    if x['checker']!=x['checker_now']: print(x['item'],x['checker'],'->',x['checker_now'],x['problems'][:1])
