"""Scrape public Kaggle competition pages (discussion threads, notebook list) via Kaggle's internal web API."""
import json, sys, time, pathlib, requests
OUT = pathlib.Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
FORUM = 11293906
s = requests.Session(); s.headers['User-Agent'] = 'Mozilla/5.0 research-script'
s.get('https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra')
def post(svc, body):
    x = s.cookies.get('XSRF-TOKEN')
    r = s.post('https://www.kaggle.com/api/i/' + svc, json=body, headers={'x-xsrf-token': x or ''})
    for k in range(6):
        if r.status_code != 429: break
        time.sleep(15*(k+1)); r = s.post("https://www.kaggle.com/api/i/" + svc, json=body, headers={"x-xsrf-token": s.cookies.get("XSRF-TOKEN") or ""})
    r.raise_for_status(); return r.json()
topics = []
for p in range(1, 100):
    j = post('discussions.DiscussionsService/GetTopicListByForumId', {'forumId': FORUM, 'page': p})
    t = j.get('topics') or []
    if not t: break
    topics += t
    print('page', p, len(t), 'count', j.get('count'))
seen = set(); topics = [t for t in topics if not (t['id'] in seen or seen.add(t['id']))]
json.dump(topics, open(OUT / 'topics_index.json', 'w', encoding='utf-8'), indent=1)
def walk(msgs, depth, lines):
    for m in msgs or []:
        a = (m.get('author') or {}).get('displayName', '?'); typ = m.get('authorType', '')
        v = (m.get('votes') or {}).get('totalVotes', 0)
        lines.append(f"\n{'  '*depth}--- [{a}{' (HOST)' if typ=='HOST' else ''}] votes={v} {m.get('postDate','')[:10]}\n")
        lines.append('\n'.join('  '*depth + l for l in (m.get('rawMarkdown') or '').splitlines()))
        walk(m.get('replies'), depth + 1, lines)
for i, t in enumerate(topics):
    f = OUT / f"topic_{t['id']}.md"
    if f.exists(): continue
    try: j = post('discussions.DiscussionsService/GetForumTopicById', {'forumTopicId': t['id'], 'includeComments': True})
    except Exception as e: print('ERR', t['id'], e); continue
    ft = j['forumTopic']; fm = ft.get('firstMessage') or {}
    lines = [f"# {ft.get('name')}\n", f"url: https://www.kaggle.com{ft.get('url')}  author: {ft.get('authorUserDisplayName')}  votes: {ft.get('totalVotes')}  date: {ft.get('postDate','')[:10]}\n\n", fm.get('rawMarkdown') or '', '\n\n## Comments\n']
    walk(ft.get('comments'), 0, lines)
    f.write_text(''.join(x if x.endswith('\n') else x + '\n' for x in lines), encoding='utf-8')
    time.sleep(2.0)
print('topics', len(topics))
