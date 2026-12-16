# Private test: can this account's Gemini key (from private dataset necogy/ntl-gen-secrets) reach the free tier?
# Prints only model names and HTTP status codes, never the key.
import glob, json, urllib.request, urllib.error, time
key = open(glob.glob('/kaggle/input/**/gemini_key.txt', recursive=True)[0]).read().strip()
B = 'https://generativelanguage.googleapis.com/v1beta'
def call(url, body=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None,
                                 headers={'x-goog-api-key': key, 'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=60) as r: return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:300]
    except Exception as e:
        return -1, str(e)[:300]
res = {}
st, d = call(f'{B}/models?pageSize=200')
names = [m['name'].split('/')[-1] for m in d.get('models', [])] if st == 200 else []
res['list_status'] = st; res['models'] = [n for n in names if 'gemini' in n]
print('list', st, res['models'] if names else d)
want = [n for n in ['gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash', 'gemini-3.1-pro-preview'] if not names or n in names]
want += [n for n in names if any(v in n for v in ('3.6-flash', '3.7-flash', '3.8-flash', '3.1-pro')) and n not in want]
for m in want:
    st, d = call(f'{B}/models/{m}:generateContent', {'contents': [{'parts': [{'text': 'Reply with one short sentence about winter.'}]}]})
    ok = st == 200
    txt = d['candidates'][0]['content']['parts'][0].get('text', '')[:80] if ok and d.get('candidates') else (d if not ok else '')
    res[m] = {'status': st, 'sample': txt if ok else str(txt)[:200]}
    print(m, st, res[m]['sample']); time.sleep(5)
json.dump(res, open('/kaggle/working/gemini_test.json', 'w'), indent=1)
