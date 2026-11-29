"""Static 5-tab website generator (rubric: Introduction, Data and Prep, Analysis, Results, Conclusion, + About You).
Text lives in site/content/<tab>.md (blank-line-separated paragraphs; '## Heading' lines; '![alt](figures/x.png)' images;
'{{table:results/x.csv}}' inserts a CSV as an HTML table; '{{links}}' inserts the code/raw/clean-data links from site/site.json).
  python tools/build_site.py        -> site/index.html (+ prints rubric warnings)   | open site/index.html or push `site/` via GitHub Pages
Rubric checks: Introduction and Conclusion >= 5 paragraphs of 7-10 sentences, each with >= 1 image on the tab."""
import csv, html, json, re, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
TABS = [("introduction", "Introduction"), ("data", "Data and Prep"), ("methods", "Analysis (Models and Methods)"), ("results", "Results"), ("conclusion", "Conclusion"), ("about", "About You")]
cfg = json.loads((SITE / "site.json").read_text()) if (SITE / "site.json").exists() else {}


def inline(t):
    t = html.escape(t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"\*(.+?)\*", r"<i>\1</i>", t)
    return re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<a href="\2">\1</a>', t)


def table(path):
    rows = list(csv.reader(open(ROOT / path, encoding="utf-8")))
    fmt = lambda c: f"{float(c):.3g}" if re.fullmatch(r"-?\d+\.\d{4,}", c) else html.escape(c)
    return "<div class='tw'><table><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in rows[0]) + "</tr>" + "".join("<tr>" + "".join(f"<td>{fmt(c)}</td>" for c in r) + "</tr>" for r in rows[1:]) + "</table></div>"


def render(name):
    f = SITE / "content" / f"{name}.md"
    if not f.exists():
        return "<p><i>(content/%s.md not written yet)</i></p>" % name, [], 0
    out, paras, imgs = [], [], 0
    for blk in re.split(r"\n\s*\n", f.read_text(encoding="utf-8").strip()):
        b = blk.strip()
        if b.startswith("## "):
            out.append(f"<h3>{inline(b[3:])}</h3>")
        elif m := re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", b):
            imgs += 1
            if not (ROOT / m.group(2)).exists():
                print(f"[warn] {name}: missing image {m.group(2)}")
            out.append(f"<figure><img src='../{m.group(2)}' alt='{html.escape(m.group(1))}'><figcaption>{inline(m.group(1))}</figcaption></figure>")
        elif m := re.fullmatch(r"\{\{table:([^}]+)\}\}", b):
            out.append(table(m.group(1)) if (ROOT / m.group(1)).exists() else f"<p><i>missing {m.group(1)}</i></p>")
        elif b == "{{links}}":
            out.append("<ul>" + "".join(f"<li><a href='{html.escape(v)}'>{html.escape(k)}</a></li>" for k, v in cfg.get("links", {}).items()) + "</ul>")
        else:
            paras.append(b)
            out.append(f"<p>{inline(b)}</p>")
    return "\n".join(out), paras, imgs


def check(name, paras, imgs):
    if name not in ("introduction", "conclusion"):
        return
    ok = [p for p in paras if 7 <= len(re.findall(r"[.!?](?:\s|$)", p)) <= 10]
    flag = "OK " if len(ok) >= 5 and imgs >= 1 else "FIX"
    print(f"[{flag}] {name}: {len(paras)} paragraphs, {len(ok)} with 7-10 sentences (need >=5), {imgs} images")
    for i, p in enumerate(paras, 1):
        n = len(re.findall(r"[.!?](?:\s|$)", p))
        if not 7 <= n <= 10:
            print(f"      paragraph {i}: {n} sentences")


body, nav = [], []
for k, (slug, title) in enumerate(TABS):
    h, paras, imgs = render(slug)
    check(slug, paras, imgs)
    nav.append(f"<button data-t='{slug}'{' class=on' if k == 0 else ''}>{title}</button>")
    body.append(f"<section id='{slug}'{'' if k == 0 else ' hidden'}><h2>{title}</h2>{h}</section>")
page = f"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>{html.escape(cfg.get('title', 'Storm-Time'))}</title>
<style>:root{{--bg:#fff;--fg:#1b1f24;--mu:#5b6570;--ac:#1f5fbf;--bd:#d8dde3}}@media(prefers-color-scheme:dark){{:root{{--bg:#12161b;--fg:#e8ecf0;--mu:#9aa5b1;--ac:#6aa7ff;--bd:#2a323b}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:16px/1.6 system-ui,sans-serif}}header{{padding:28px 20px 8px;max-width:980px;margin:auto}}h1{{margin:0;font-size:1.7rem}}header p{{color:var(--mu);margin:.3rem 0}}
nav{{display:flex;flex-wrap:wrap;gap:6px;max-width:980px;margin:12px auto;padding:0 20px;position:sticky;top:0;background:var(--bg)}}nav button{{border:1px solid var(--bd);background:none;color:var(--fg);padding:8px 14px;border-radius:8px;cursor:pointer}}nav .on{{background:var(--ac);color:#fff;border-color:var(--ac)}}
main{{max-width:980px;margin:auto;padding:0 20px 60px}}figure{{margin:18px 0}}img{{max-width:100%}}figcaption{{color:var(--mu);font-size:.9rem}}.tw{{overflow-x:auto}}table{{border-collapse:collapse;font-size:.88rem}}td,th{{border:1px solid var(--bd);padding:4px 8px;text-align:right}}th:first-child,td:first-child{{text-align:left}}a{{color:var(--ac)}}</style>
<header><h1>{html.escape(cfg.get('title', 'Storm-Time'))}</h1><p>{html.escape(cfg.get('subtitle', ''))}</p></header><nav>{''.join(nav)}</nav><main>{''.join(body)}</main>
<script>document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>{{document.querySelectorAll('nav button').forEach(x=>x.classList.toggle('on',x===b));document.querySelectorAll('section').forEach(s=>s.hidden=s.id!==b.dataset.t);scrollTo(0,0);location.hash=b.dataset.t}});
if(location.hash){{const b=document.querySelector(`nav button[data-t="${{location.hash.slice(1)}}"]`);b&&b.click()}}</script>"""
(SITE / "index.html").write_text(page, encoding="utf-8")
print("wrote site/index.html")
