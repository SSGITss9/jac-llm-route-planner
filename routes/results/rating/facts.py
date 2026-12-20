import json,sys
sys.path.insert(0,'.')
from routes import planner as P
pick=json.load(open('/tmp/pick.json'))
def seq(steps):
    out=[]
    for st in steps or []:
        n=st.get('road') or st.get('name')
        if n and (not out or out[-1]!=n): out.append(n)
    return ', '.join(out)
def roads(f,n=6): return '; '.join(f"{r['road']} ({r['length_m']/1000:.2f} km)" if isinstance(r,dict) and 'length_m' in r else str(r) for r in (f.get('main_roads') or [])[:n])
out=[]
for k,it in enumerate(pick,1):
    q=it['request']; w='length' if q.get('optimise')=='shortest' else 'travel_time'
    try:
        if q.get('stops'):
            stops=[q['origin'],*q['stops']]+([q['destination']] if q.get('destination') else [])
            mode='return' if q.get('return_to_start') else ('fixed_end' if q.get('destination') else 'open')
            f=P.plan_trip(q['city'],stops,weight=w,mode=mode,keep_order=q.get('keep_order',False))
            legs=' | '.join(f"{i+1}. {L['from']} → {L['to']}: {L['distance_km']:.2f} km, {L['travel_time_min']:.1f} min; roads in order: {seq(L.get('steps'))}" for i,L in enumerate(f['legs']))
            facts=(f"TRIP ({f['optimised_for']}, mode {mode}{', order kept' if f['keep_order'] else ''}). Total {f['distance_km']:.2f} km, {f['travel_time_min']:.1f} min. "
                   f"Visiting order: {' → '.join(f['stops_in_order'])}. Legs: {legs}. Saving vs given order: {f['saving_vs_given_order_pct']}%.")
        else:
            f=P.plan(q['city'],q['origin'],q['destination'],weight=w,alternatives=q.get('alternatives',0))
            facts=(f"ROUTE ({f.get('optimised_for', w)}). From {f['origin']['label']} to {f['destination']['label']}. {f['distance_km']:.2f} km, {f['travel_time_min']:.1f} min. "
                    f"Main roads: {roads(f)}. All roads in order: {seq(f.get('steps'))}." + ((" Alternatives: " + '; '.join('%.2f km / %.1f min' % (a['distance_km'], a['travel_time_min']) for a in f['alternatives']) + '.') if f.get('alternatives') else ''))
        warn=' '.join(f.get('warnings') or [])
    except Exception as e:
        facts=f'(could not re-plan: {e})'; warn=''
    out.append(dict(item=f"R{k:02d}",facts=facts,warnings=warn,**it))
    print(k, it['checker'], facts[:90])
json.dump(out,open('/tmp/items_facts.json','w'),ensure_ascii=False,indent=1)
