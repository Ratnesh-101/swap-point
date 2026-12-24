"""python check.py http://127.0.0.1:8000/   Layout acceptance checks (needs playwright)."""
import sys
from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000/"
JS = """() => {
 const R=[], vis=e=>{const b=e.getBoundingClientRect(),s=getComputedStyle(e);return b.width>1&&b.height>1&&s.visibility!='hidden'&&b.right>0};
 const P=s=>(s.match(/[\\d.]+/g)||[]).map(Number), L=c=>{const f=c.slice(0,3).map(v=>{v/=255;return v<=.03928?v/12.92:((v+.055)/1.055)**2.4});return .2126*f[0]+.7152*f[1]+.0722*f[2]};
 let min=99, con=99; const w=document.createTreeWalker(document.body,4); let n;
 while(n=w.nextNode()){ if(!n.textContent.trim()) continue; const e=n.parentElement; if(!vis(e)||e.closest('.vh,script,option')) continue;
  const s=getComputedStyle(e); min=Math.min(min,parseFloat(s.fontSize));
  const b=e.getBoundingClientRect(); if(b.left<-1||b.right>innerWidth+1) R.push('text off screen: '+n.textContent.trim().slice(0,40));
  if(!e.closest('svg')){ let q=e,bg=[255,255,255]; while(q){const c=P(getComputedStyle(q).backgroundColor); if(c.length==3||c[3]==1){bg=c;break} q=q.parentElement}
   const a=L(P(s.color)),d=L(bg); con=Math.min(con,(Math.max(a,d)+.05)/(Math.min(a,d)+.05)); } }
 if(min<16) R.push('smallest text '+min+'px'); if(con<4.5) R.push('contrast '+con.toFixed(2));
 if(document.documentElement.scrollWidth>innerWidth) R.push('sideways scroll');
 for(const e of document.querySelectorAll('button,input,select,summary')){const b=e.getBoundingClientRect(); if(vis(e)&&!e.closest('.mock')&&b.height<44) R.push('small target: '+(e.id||e.textContent.slice(0,20)))}
 for(const p of document.querySelectorAll('p')){ if(!vis(p)) continue; const r=document.createRange(); r.selectNodeContents(p); const y=new Set([...r.getClientRects()].map(b=>Math.round(b.top/8))); if(y.size>1&&p.textContent.length/y.size>80) R.push('long lines: '+p.textContent.slice(0,40)) }
 let css=''; for(const s of document.styleSheets) for(const r of s.cssRules) css+=r.cssText;
 for(const e of document.querySelectorAll('[class]')) for(const c of e.classList) if(!css.includes('.'+c)) R.push('class with no CSS: '+c);
 const t=[...document.querySelectorAll('svg text')]; for(let i=0;i<t.length;i++)for(let j=i+1;j<t.length;j++){ if(t[i].ownerSVGElement!=t[j].ownerSVGElement) continue; const a=t[i].getBoundingClientRect(),b=t[j].getBoundingClientRect(); if(a.left<b.right-1&&b.left<a.right-1&&a.top<b.bottom-4&&b.top<a.bottom-4) R.push('overlapping labels: '+t[i].textContent+' / '+t[j].textContent)}
 return {fail:[...new Set(R)],min,con:+con.toFixed(1),words:document.body.innerText.split(/\\s+/).length,height:document.documentElement.scrollHeight,visual:Math.round(document.querySelector('#pitch').getBoundingClientRect().bottom)} }"""
bad = 0
with sync_playwright() as p:
    b = p.chromium.launch()
    for w, h in ((360, 740), (390, 844), (768, 1024), (1280, 800), (1920, 1080)):
        g = b.new_page(viewport={"width": w, "height": h}); errs = []
        g.on("console", lambda m: errs.append(m.text) if m.type in ("error", "warning") else None)
        g.on("pageerror", lambda e: errs.append(str(e)))
        g.goto(URL); g.wait_for_timeout(1300)
        for o in (["A", "B", "C"] if g.locator("#outcome").count() else [None]):
            if o: g.select_option("#outcome", o); g.wait_for_timeout(1000)
            first = g.evaluate(JS)
            if w in (390, 1280): g.screenshot(path=f"shots/{w}-{o}.png")
            g.locator("[data-call=swap]").click(); g.wait_for_timeout(600)
            r = g.evaluate(JS); g.evaluate("scrollTo(0,0)")
            fail = r["fail"] + errs + ([f"visual ends at {first['visual']}px, below the first screen"] if w in (390, 1280) and first["visual"] > h else [])
            bad += len(fail); print(w, o, {k: r[k] for k in ("min", "con", "words", "height")}, fail or "ok")
        if w in (390, 1280): g.screenshot(path=f"shots/{w}-full.png", full_page=True)
        if w == 1280:
            pdf = g.pdf(prefer_css_page_size=True); pages = pdf.count(b"/Type /Page\n") or pdf.count(b"/Type /Page ")
            open("shots/print.pdf", "wb").write(pdf); print("print pages", pages); bad += pages != 1
    b.close()
sys.exit(bool(bad))
