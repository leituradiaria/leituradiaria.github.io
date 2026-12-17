# Abre a app em modo demo (Brasil e Portugal), espera pelo top da Apple Books e grava-o na linha "const HOT0 = ..." da app.
# Se faltar algum país ou vier curto, não mexe em nada (a app continua com a lista anterior).
import json, random, re, sys
from playwright.sync_api import sync_playwright

GRAB = """(()=>{try{const h=JSON.parse(localStorage.getItem('ld-v4')).hot4;
 return h&&h.at>Date.now()-3600e3&&h.hot.length>=10&&h.fresh.length>12?{cc:h.cc,lang:h.lang,src:h.src,hot:h.hot.slice(0,20),fresh:h.fresh.slice(0,30)}:null}catch(e){return null}})()"""
out = {}
with sync_playwright() as p:
    b = p.chromium.launch()
    for loc, tz, cc in (('pt-BR', 'America/Sao_Paulo', 'br'), ('pt-PT', 'Europe/Lisbon', 'pt')):
        pg = b.new_context(locale=loc, timezone_id=tz, viewport={'width': 390, 'height': 844}).new_page()
        pg.goto('https://leituradiaria.github.io/app/?demo&x=%d#explorar' % random.randint(1, 10**9))
        r = None
        for _ in range(90):
            pg.wait_for_timeout(1000)
            r = pg.evaluate(GRAB)
            if r: break
        if not r or r['cc'] != cc: sys.exit('sem top para %s' % cc)
        out[cc] = r
    b.close()
line = 'const HOT0 = ' + json.dumps(out, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/') + ';'
for f in ('app/index.html', 'teste/index.html'):
    s = open(f, encoding='utf8').read()
    n = len(re.findall(r'^const HOT0 = .*;(?=\r?$)', s, flags=re.M))
    if n != 1: print(f, 'sem linha HOT0, ignorado'); continue
    open(f, 'w', encoding='utf8', newline='').write(re.sub(r'^const HOT0 = .*;(?=\r?$)', lambda m: line, s, flags=re.M))
    print(f, 'ok', {k: (len(v['hot']), len(v['fresh'])) for k, v in out.items()})
