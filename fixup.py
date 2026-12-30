"""Prototype: a screen to correct the tracking by hand. Hide a referee, swap a team, add a player the tracker missed.

python fixup.py play.mp4 --tracks play.pkl [--fixes play_fixes.json]
It opens a page on this computer only. Save writes the fixes file; madden.py and full.py read it with --fixes.
"""
import argparse
import json
import pickle
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path as File

import cv2
import numpy as np

from graphics import visible
from tagger import HEIGHT, WIDTH, open_video, read

EMPTY = {"hide": [], "show": [], "swap": [], "add": []}


def check(fixes, count, players):
    """Only numbers in the expected places get through."""
    out = {name: sorted({int(i) for i in fixes[name] if 0 <= int(i) < players}) for name in ("hide", "show", "swap")}
    out["add"] = []
    for new in fixes["add"]:
        marks = {int(k): [float(x), float(y)] for k, (x, y) in new["marks"].items() if 0 <= int(k) < count}
        if marks:
            out["add"].append({"team": int(bool(new["team"])), "height": min(900., max(10., float(new["height"]))), "marks": marks})
    return out


def apply(tracks, path):
    """Put the fixes into the tracks. Returns the track numbers to hide and the ones to show in any case."""
    fixes = check(json.loads(File(path).read_text(encoding="utf8")), tracks["count"], len(tracks["players"]))
    for i in fixes["swap"]:
        team, places = tracks["players"][i]
        tracks["players"][i] = {k: 1 - t for k, t in team.items()}, places
    show = set(fixes["show"])
    for new in fixes["add"]:
        at = sorted(new["marks"])
        there = np.array([(tracks["to_first"][k] @ [*new["marks"][k], 1])[:2] for k in at])
        steps = range(at[0], at[-1] + 1)
        places = {k: np.array([*(np.interp(k, at, there[:, c]) for c in range(2)), new["height"]]) for k in steps}
        show.add(len(tracks["players"]))
        tracks["players"].append(({k: new["team"] for k in steps}, places))
    return set(fixes["hide"]), show


def pictures(path, count, fps):
    """The play as JPEG pictures, at the rate the tracks were made."""
    video, out = open_video(path), []
    every = max(1, round((video.get(cv2.CAP_PROP_FPS) or fps) / fps))
    while len(out) < count:
        ok, picture = read(video)
        if not ok:
            break
        out.append(cv2.imencode(".jpg", picture, [1, 88])[1].tobytes())
        for _ in range(every - 1):
            video.grab()
    return out


def serve(images, tracks, fixes_path, port):
    count = min(len(images), tracks["count"])
    people = [[[i, team, round(x, 1), round(y, 1), round(h, 1)] for i, team, x, y, h in visible(tracks, k)] for k in range(count)]
    saved = check(json.loads(fixes_path.read_text(encoding="utf8")), count, len(tracks["players"])) if fixes_path.exists() else EMPTY
    camera = [np.asarray(tracks["to_first"][k], float).tolist() for k in range(count)]
    data = json.dumps({"count": count, "fps": tracks["fps"], "people": people, "camera": camera, "fixes": saved}).encode()

    class Page(BaseHTTPRequestHandler):
        def answer(self, body, kind, code=200):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def local(self):
            """Other web pages open in the browser must not be able to use this one."""
            home = f"127.0.0.1:{self.server.server_port}"
            return self.headers.get("Host") == home and self.headers.get("Origin", f"http://{home}") == f"http://{home}"

        def do_GET(self):
            name = self.path.strip("/")
            if not self.local():
                self.answer(b"no", "text/plain", 403)
            elif name == "":
                self.answer(HTML.encode(), "text/html; charset=utf-8")
            elif name == "data":
                self.answer(data, "application/json")
            elif name.isdigit() and int(name) < count:
                self.answer(images[int(name)], "image/jpeg")
            else:
                self.answer(b"not found", "text/plain", 404)

        def do_POST(self):
            size = int(self.headers.get("Content-Length", 0))
            if not self.local() or self.path != "/save" or size > 5_000_000:
                return self.answer(b"no", "text/plain", 403)
            try:
                fixes = check(json.loads(self.rfile.read(size)), count, len(tracks["players"]))
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                return self.answer(f"not saved: {error}".encode(), "text/plain", 400)
            fresh = fixes_path.with_suffix(".new")
            fresh.write_text(json.dumps(fixes, indent=1), encoding="utf8")
            fresh.replace(fixes_path)
            self.answer(b"saved", "text/plain")

        def log_message(self, *_):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Page)


HTML = """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>Fix the play</title><style>
body{margin:0;background:#10141a;color:#e8edf3;font:15px/1.4 "Segoe UI",sans-serif;display:flex;flex-direction:column;height:100vh}
#stage{flex:1;min-height:0;display:flex;justify-content:center;align-items:center;padding:8px}canvas{max-width:100%;max-height:100%;cursor:crosshair}
#bar{display:flex;gap:10px;align-items:center;padding:8px 14px;background:#1a212b;flex-wrap:wrap}
button{background:#2b3645;color:inherit;border:1px solid #435268;border-radius:6px;padding:7px 12px;font:inherit;cursor:pointer}
button.on{background:#ffc828;color:#111;border-color:#ffc828}button:focus-visible,input:focus-visible{outline:2px solid #6db3ff}
#when{flex:1;min-width:200px}#say{min-width:230px;color:#aebccd}</style>
<div id="stage"><canvas id="c" width="1920" height="1080"></canvas></div>
<div id="bar"><button id="play">Play</button><input id="when" type="range" min="0" value="0" aria-label="Picture"><span id="k"></span></div>
<div id="bar"><button data-m="hide" class="on">Hide / show</button><button data-m="swap">Swap team</button>
<button data-m="add0">Add blue player</button><button data-m="add1">Add orange player</button><button id="done">Finish player</button>
<button id="undo">Undo</button><button id="save">Save</button><span id="say" role="status"></span></div>
<script>
const $=i=>document.getElementById(i),g=$('c').getContext('2d'),BLUE='#1ebeff',ORANGE='#ff9614';let D,F,k=0,mode='hide',now=null,playing=0,past=[],pic={};
const tell=t=>$('say').textContent=t,keep=()=>{past.push(JSON.stringify([F,F.add.indexOf(now)]));if(past.length>200)past.shift()};
const help={hide:'Click a player to hide or show the ring',swap:'Click a player to change the team',add0:'Click the feet, move on, click again. Then Finish player',add1:'Click the feet, move on, click again. Then Finish player'};
function load(n){return pic[n]||(pic[n]=new Promise(r=>{const i=new Image;i.onload=()=>r(i);i.src='/'+n}))}
const mul=(m,p)=>[m[0][0]*p[0]+m[0][1]*p[1]+m[0][2],m[1][0]*p[0]+m[1][1]*p[1]+m[1][2]];
function back(m,p){const[a,b,c]=m[0],[d,e,f]=m[1],q=a*e-b*d,x=p[0]-c,y=p[1]-f;return[(e*x-b*y)/q,(a*y-d*x)/q]}
function where(a){const t=Object.keys(a.marks).map(Number).sort((x,y)=>x-y);if(!t.length||k<t[0]||k>t[t.length-1])return null;
 const w=n=>mul(D.camera[n],a.marks[n]);let i=t.findIndex(n=>n>=k),v=w(t[i]);if(t[i]!=k){const u=w(t[i-1]),s=(k-t[i-1])/(t[i]-t[i-1]);v=[u[0]+(v[0]-u[0])*s,u[1]+(v[1]-u[1])*s]}return back(D.camera[k],v)}
function ring(x,y,h,color,label,off,wide){g.globalAlpha=off?.35:1;g.strokeStyle=off?'#ddd':color;g.lineWidth=wide||4;g.setLineDash(off?[6,6]:[]);g.beginPath();g.ellipse(x,y,Math.max(12,h*.32),Math.max(6,h*.13),0,0,7);g.stroke();g.setLineDash([]);
 g.font='600 20px Segoe UI';g.lineWidth=4;g.strokeStyle='#000';g.strokeText(label,x+h*.34,y+6);g.fillStyle='#fff';g.fillText(label,x+h*.34,y+6);g.globalAlpha=1}
async function draw(){const n=k,i=await load(n);if(n!=k)return;g.drawImage(i,0,0,1920,1080);
 for(const[i,t,x,y,h]of D.people[k])ring(x,y,h,(t^F.swap.includes(i))?ORANGE:BLUE,i,F.hide.includes(i));
 for(const a of F.add){const p=where(a);if(p)ring(p[0],p[1],a.height,a.team?ORANGE:BLUE,'+',false,a==now?7:4)}
 $('when').value=k;$('k').textContent='Picture '+k+' of '+(D.count-1);for(let j=1;j<6;j++)if(k+j<D.count)load(k+j);for(const j in pic)if(Math.abs(j-k)>40)delete pic[j]}
function go(n){k=Math.max(0,Math.min(D.count-1,n));return draw()}
$('c').onclick=e=>{const r=$('c').getBoundingClientRect(),x=(e.clientX-r.left)*1920/r.width,y=(e.clientY-r.top)*1080/r.height;
 if(mode.startsWith('add')){keep();if(!now){const near=D.people[k].map(p=>[Math.abs(p[3]-y),p[4]]).sort((a,b)=>a[0]-b[0])[0];now={team:+mode[3],height:near?near[1]:80,marks:{}};F.add.push(now)}
  now.marks[k]=[Math.round(x),Math.round(y)];tell(Object.keys(now.marks).length+' marks. Go to a later picture and click again');return draw()}
 let best=null,far=1e9;for(const p of D.people[k]){const d=Math.hypot(p[2]-x,(p[3]-p[4]*.4-y)*.6);if(d<far&&d<p[4]*.7){far=d;best=p[0]}}
 if(best===null){const i=F.add.findIndex(a=>{const p=where(a);return p&&Math.hypot(p[0]-x,p[1]-a.height*.4-y)<a.height*.7});if(i<0)return tell('No player there. Use Add to put one in');
  keep();if(mode=='hide')F.add.splice(i,1);else F.add[i].team^=1;tell(mode=='hide'?'Added player removed':'Team changed');return draw()}
 keep();const l=F[mode],i=l.indexOf(best);i<0?l.push(best):l.splice(i,1);if(mode=='hide')F.show=i<0?F.show.filter(n=>n!=best):[...F.show,best];tell('Player '+best+(mode=='hide'?(i<0?' hidden':' shown'):' changed team'));draw()};
document.querySelectorAll('[data-m]').forEach(b=>b.onclick=()=>{now=null;mode=b.dataset.m;document.querySelectorAll('[data-m]').forEach(o=>o.classList.toggle('on',o==b));tell(help[mode]);draw()});
$('done').onclick=()=>{now=null;tell('Player finished');draw()};
$('undo').onclick=()=>{if(!past.length)return tell('Nothing to undo');const[f,i]=JSON.parse(past.pop());F=f;now=i<0?null:F.add[i];tell('Undone');draw()};
$('save').onclick=async()=>{try{const r=await fetch('/save',{method:'POST',body:JSON.stringify(F)});tell(r.ok?'Saved':await r.text())}catch{tell('Not saved: the program is not running')}};
$('when').oninput=e=>go(+e.target.value);$('play').onclick=async()=>{playing^=1;$('play').textContent=playing?'Stop':'Play';while(playing){const t=performance.now();await go(k+1<D.count?k+1:0);await new Promise(r=>setTimeout(r,Math.max(4,1000/D.fps-(performance.now()-t))))}};
addEventListener('keydown',e=>{if(e.target.type=='range')return;if(e.key=='ArrowRight')go(k+(e.shiftKey?10:1));if(e.key=='ArrowLeft')go(k-(e.shiftKey?10:1))});
fetch('/data').then(r=>r.json()).then(d=>{D=d;F=d.fixes;$('when').max=d.count-1;tell(help.hide);go(+(location.hash.slice(1)||0))});
</script></html>"""


def main():
    options = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("video")
    options.add_argument("--tracks", required=True)
    options.add_argument("--fixes", help="where to save; next to the tracks file if left out")
    options.add_argument("--port", type=int, default=8123)
    options.add_argument("--quiet", action="store_true", help="do not open the browser")
    options = options.parse_args()
    tracks = pickle.loads(File(options.tracks).read_bytes())  # only ever our own file
    fixes = File(options.fixes) if options.fixes else File(options.tracks).with_name(File(options.tracks).stem + "_fixes.json")
    page = serve(pictures(options.video, tracks["count"], tracks["fps"]), tracks, fixes, options.port)
    print(f"http://127.0.0.1:{options.port}/  saves to {fixes}  (Ctrl+C to stop)", flush=True)
    if not options.quiet:
        webbrowser.open(f"http://127.0.0.1:{options.port}/")
    try:
        page.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
