import json,glob,random,sys
sys.path.insert(0,'.')
from routes import planner as P
items=[];seen=set()
for f in sorted(glob.glob('routes/results/talk_eval_*.jsonl')):
    for l in open(f):
        r=json.loads(l)
        for a in r.get('attempts') or []:
            t=a['text'].strip()
            if not t or t in seen: continue
            seen.add(t)
            items.append(dict(src=f.split('/')[-1],case=r['id'],label=r.get('label'),request=r['request'],
                              text=t,checker='accept' if not a.get('problems') else 'reject',problems=a.get('problems',[]),attempt=a['attempt']))
rej=[i for i in items if i['checker']=='reject']; acc=[i for i in items if i['checker']=='accept']
print('unique accepted',len(acc),'rejected',len(rej))
random.seed(2025)
trips=[i for i in acc if i['request'].get('stops')]; single=[i for i in acc if not i['request'].get('stops')]
pick=rej+random.sample(trips,min(12,len(trips)))+random.sample(single,60-len(rej)-min(12,len(trips)))
random.shuffle(pick)
json.dump(pick,open('/tmp/pick.json','w'),ensure_ascii=False)
