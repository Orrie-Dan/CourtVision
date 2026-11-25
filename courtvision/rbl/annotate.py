"""One-page lane-corner annotation tool for many frames (ground truth for lane detection).

The page shows each frame in turn; the annotator clicks the 4 corners of the painted lane in
LANE_CORNER_ORDER, or marks the frame "not visible". "Download JSON" saves
{"<venue>/<frame index>": [[x, y] x4] | null} for `load_ground_truth`.
"""
import base64
import json
from pathlib import Path

import cv2

CORNER_LABELS = (
    "BASELINE corner on the NEAR side (lower lane line)",
    "BASELINE corner on the FAR side (upper lane line)",
    "FREE-THROW corner on the FAR side (upper lane line)",
    "FREE-THROW corner on the NEAR side (lower lane line)",
)

_TEMPLATE = """<!DOCTYPE html>
<html><head><meta charset="UTF-8"><title>CourtVision RBL lane ground truth</title>
<style>
body{font-family:Arial;margin:16px;background:#f2f2f2}#c{position:relative;width:1280px;max-width:100%}
#img{width:100%;display:block;cursor:crosshair}#ov{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
button{padding:8px 14px;margin:4px 6px 4px 0}#ins{font-size:18px;font-weight:bold}.hint{color:#555}
</style></head><body>
<h2 id="t"></h2>
<p class="hint">Click the corners of the <b>dark painted area</b> (where the paint meets the white boundary line), in
the order asked. If a corner is hidden by a player, click where it would be. If the lane is not fully visible
(out of frame, under the score bar, not the main camera), press <b>Not visible</b>.</p>
<p id="ins"></p>
<div id="c"><img id="img"><canvas id="ov" width="1280" height="720"></canvas></div>
<p><button onclick="undo()">Undo</button><button onclick="skip()">Not visible</button>
<button onclick="go(-1)">&larr; Prev</button><button onclick="go(1)">Next &rarr;</button>
<button onclick="dl()"><b>Download JSON</b></button> <span id="prog"></span></p>
<script>
const frames=__FRAMES__, labels=__LABELS__; let i=0; const ans={};
const img=document.getElementById("img"), ctx=document.getElementById("ov").getContext("2d");
img.addEventListener("click",e=>{const k=frames[i].key; let p=ans[k]; if(!Array.isArray(p)){p=[];ans[k]=p;}
 if(p.length>=4)return; const r=img.getBoundingClientRect();
 p.push([Math.round((e.clientX-r.left)*img.naturalWidth/r.width*10)/10,Math.round((e.clientY-r.top)*img.naturalHeight/r.height*10)/10]);
 draw(); if(p.length===4)setTimeout(()=>go(1),350);});
function draw(){const k=frames[i].key,p=ans[k];ctx.clearRect(0,0,1280,720);
 document.getElementById("t").textContent=`${i+1} / ${frames.length}: ${k}`;
 if(Array.isArray(p)){ctx.strokeStyle="lime";ctx.lineWidth=1;ctx.beginPath();p.forEach(([x,y],j)=>j?ctx.lineTo(x,y):ctx.moveTo(x,y));
  if(p.length===4)ctx.closePath();ctx.stroke();
  p.forEach(([x,y],j)=>{ctx.beginPath();ctx.arc(x,y,4,0,7);ctx.fillStyle="red";ctx.fill();ctx.font="bold 16px Arial";
  ctx.fillStyle="yellow";ctx.fillText("P"+(j+1),x+8,y-8);});}
 document.getElementById("ins").textContent=p===null?"Marked NOT VISIBLE":
  (Array.isArray(p)&&p.length===4?"Done for this frame":"Click P"+((Array.isArray(p)?p.length:0)+1)+": "+labels[Array.isArray(p)?p.length:0]);
 const done=frames.filter(f=>f.key in ans&&(ans[f.key]===null||ans[f.key].length===4)).length;
 document.getElementById("prog").textContent=`${done} / ${frames.length} done`;}
function show(){img.src="data:image/jpeg;base64,"+frames[i].img;draw();}
function go(d){i=Math.min(frames.length-1,Math.max(0,i+d));show();}
function undo(){const p=ans[frames[i].key];if(p===null)delete ans[frames[i].key];else if(Array.isArray(p))p.pop();draw();}
function skip(){ans[frames[i].key]=null;go(1);}
function dl(){const out={};for(const f of frames){const p=ans[f.key];if(p===null||(Array.isArray(p)&&p.length===4))out[f.key]=p;}
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{type:"application/json"}));
 a.download="__DOWNLOAD__";a.click();}
show();
</script></body></html>"""


def write_annotation_page(items, out_path, download_name: str = "rbl_lane_ground_truth.json") -> Path:
    """items: iterable of (key, BGR frame). Frames are embedded as JPEG (quality 95). The page saves the
    answers as `download_name`."""
    frames = []
    for key, frame in items:
        assert frame.shape[:2] == (720, 1280), "the page assumes 1280x720 frames"
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        assert ok
        frames.append({"key": key, "img": base64.b64encode(jpg.tobytes()).decode("ascii")})
    html = _TEMPLATE.replace("__FRAMES__", json.dumps(frames)).replace("__LABELS__", json.dumps(CORNER_LABELS)).replace("__DOWNLOAD__", download_name)
    out_path = Path(out_path)
    out_path.write_text(html, encoding="utf-8")
    return out_path


def load_ground_truth(path) -> dict:
    """{(venue, frame index): (4, 2) list of corners or None (lane not visible)}."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for key, pts in raw.items():
        venue, idx = key.rsplit("/", 1)
        assert pts is None or (len(pts) == 4 and all(len(p) == 2 for p in pts)), f"bad entry {key}"
        out[(venue, int(idx))] = pts
    return out
