import json,sys,re
d=json.load(open(sys.argv[1],encoding='utf-8'))
out=[]
for p in d['passages']:
    t=re.sub(r'\(https?://[^)]*\)','',p['text'])
    t=re.sub(r'\[§[^\]]*\]','',t)
    if t.count('Cited by')>2: continue
    out.append('-- '+t[:4500])
sys.stdout.buffer.write('\n'.join(out).encode('utf-8'))
