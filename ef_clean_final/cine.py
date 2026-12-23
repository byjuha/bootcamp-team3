"""Self-contained viewer. Only encoded frames and numerical series are embedded."""
import base64,json,cv2,numpy as np
from study import overlay,area,dice

def encode(img):
    return base64.b64encode(cv2.imencode('.png',img[:,:,::-1])[1]).decode('ascii')

def viewer(result,key,val=None,ref=None,cal=False):
    data={}
    for v,(xs,ms,r) in result['stacks'].items():
        data[v]=[dict(raw=encode(overlay(x,np.zeros_like(m),0,False)),
                      lv=encode(overlay(x,m,.34,False)),all=encode(overlay(x,m,.32,True)),
                      area=area(m,r)) for x,m in zip(xs,ms)]
        for i,gt in result.get('truth',{}).get(v,{}).items():
            if i not in (0,len(xs)-1):continue
            frame=data[v][i]
            frame['gt']={'lv':encode(overlay(xs[i],gt,.34,False)),
                         'all':encode(overlay(xs[i],gt,.32,True)),
                         'area':area(gt,r),'dice':dice(ms[i],gt)}
            frame['phase']=r.get('phase','ED' if i==0 else 'ES')
    y=result['series'].get('endpoints')
    z=result['series'].get(key)
    obj=dict(val=val,ref=ref,cal=cal,data=data,raw=[] if y is None else y.tolist(),fit=[] if z is None else z.tolist())
    return PAGE.replace('__DATA__',json.dumps(obj,allow_nan=False))

PAGE="""<!doctype html><html lang="ko"><meta charset="UTF-8"><style>
*{box-sizing:border-box}
body{margin:0;color:#f7fafc;font:14px system-ui,"Malgun Gothic",sans-serif;font-variant-numeric:tabular-nums;background:#0b131d;border-radius:15px;overflow:hidden}
#stats{display:grid;grid-template-columns:1.17fr 1fr 1fr 1fr;background:#111f30;padding:21px 0}
.cell{padding:0 clamp(10px,2.1vw,32px);border-left:1px solid #314054;min-width:0}
.cell:first-child{border:none}
.label{color:#c4d0de;font-weight:600;letter-spacing:-.025em}
.value{font-size:clamp(26px,3.7vw,50px);line-height:1.3;font-weight:730;letter-spacing:-.045em;white-space:nowrap}
.value em{font-size:.49em;margin-left:5px;letter-spacing:0;font-style:normal;font-weight:550}
.sub{font-size:13px;color:#a8b9cc;min-height:19px}
#estimate{color:#62ead0}#error{color:#ffc678}
header,footer,.group,#legend{display:flex;align-items:center;gap:6px}
header{justify-content:space-between;padding:11px 15px;flex-wrap:wrap}
.group{gap:3px}
button{font:inherit;font-weight:620;color:#c6d0de;cursor:pointer;background:transparent;border:0;padding:8px 14px;border-radius:7px}
button:hover{background:#253446}
button.on{background:#e5edf6;color:#0c1a2b}
#views{display:flex;gap:1px;background:#2b3b4d}
section{min-width:0;flex:1;position:relative;background:#000}
img{display:block;width:100%;height:clamp(335px,43vw,440px);object-fit:contain}
#views.dual img{height:clamp(335px,43vw,440px)}
.tag,.count{position:absolute;background:#09131edb;padding:6px 10px;border-radius:6px;font-size:13px;left:13px;top:13px}
.count{left:auto;right:13px;color:#dce5ef}
#legend{position:absolute;bottom:12px;left:50%;transform:translateX(-50%);border-radius:8px;background:#06121fd9;white-space:nowrap;font-size:12px;padding:5px 11px}
#legend:empty{display:none}
footer{padding:12px 16px;gap:10px}
input{flex:1;min-width:32px;accent-color:#66e2cb;cursor:pointer}
#play{background:#66e2cb;color:#082225;min-width:82px}
#time{min-width:44px;text-align:right;color:#c7d6e4}
button[hidden],section[hidden],footer[hidden],.group[hidden]{display:none}
#analysis-layout{display:grid;grid-template-columns:minmax(0,1.65fr) minmax(280px,1fr);gap:1px;background:#314054}
#video-panel{min-width:0;background:#0b131d}
#charts{min-width:0;background:#111f30;padding:12px;display:grid;gap:9px;align-content:start}
.chart-card{border:1px solid #314054;border-radius:9px;padding:10px 12px;background:#0e1b2a}
.chart-card h3{font-size:14px;margin:0 0 8px;color:#f7fafc}
.bar-label{display:flex;justify-content:space-between;gap:6px;font-size:12px;margin:5px 0 3px}
.bar-track{height:9px;background:#293b4c;border-radius:3px;overflow:hidden}.bar-fill{height:100%;border-radius:3px}
.chart-card svg{display:block;width:100%;height:auto}.chart-legend{display:flex;justify-content:center;gap:14px;font-size:12px}
#charts[hidden]{display:none}#analysis-layout.no-charts{grid-template-columns:1fr}
@media(max-width:760px){#analysis-layout{grid-template-columns:1fr}#charts{grid-template-columns:1fr}}
#stats.single{grid-template-columns:1fr}
#area.split{font-size:clamp(21px,2.7vw,36px);line-height:1.8}
@media(max-width:640px){
#stats{grid-template-columns:1fr 1fr;row-gap:15px;padding:13px 0}
.cell:nth-child(3){border:0}.value{font-size:29px}.sub,.label{font-size:12px}
header{padding:9px}button{padding:7px 9px;font-size:12px}
img{height:300px}#views.dual img{height:235px}
.tag,.count{font-size:11px;padding:3px;top:7px;left:5px}
.count{left:auto;right:5px}footer{padding:11px 7px;gap:2px}#play{min-width:61px}}
#compare{border:1px solid #69d9bf;color:#80ebd1}#compare.on{background:#70e5ca;color:#082225}
#compare:disabled{color:#909dac;border-color:#465568;cursor:default}
#match{display:flex;align-items:center;justify-content:center;gap:14px;padding:10px 0}
#match[hidden],#views[hidden],#pair[hidden]{display:none}
#pair{display:flex;gap:2px;background:#364255}
#pair .tag{position:static;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;padding:10px 12px;border-radius:0}
#pair .tag b{font-weight:500}
#pair section:first-child .tag{color:#73e6cb}
#pair section:last-child .tag{color:#acccff}
#match span{font-weight:650;color:#83e8cc}
#match button:disabled{opacity:.4}
@media(max-width:640px){#pair img{height:235px}#pair .tag{font-size:12px;padding:7px}}
</style>
<div id="stats">
<div class="cell"><div class="label" id="alabel">좌심실 면적</div><div class="value" id="area"></div><div class="sub" id="asub"></div></div>
<div class="cell"><div class="label" id="plabel">AI 추정 박출률</div><div class="value" id="estimate"></div><div class="sub" id="method"></div></div>
<div class="cell"><div class="label">CAMUS EF</div><div class="value" id="ref"></div><div class="sub" id="source"></div></div>
<div class="cell"><div class="label">절대오차</div><div class="value" id="error"></div><div class="sub" id="relative"></div></div>
</div>
<div id="analysis-layout"><div id="video-panel"><header>
<div class="group" id="switch"><button id="four">4CH</button><button id="two">2CH</button><button id="both">동시 비교</button></div>
<div class="group" id="modes"><button id="raw">원본</button><button id="lv">좌심실</button><button id="all">전체 구조</button></div>
<button id="compare">정답 비교</button>
</header>
<div id="match" hidden><div><button id="gted">ED</button><button id="gtes">ES</button></div><span id="dice"></span></div>
<div id="pair" hidden><section><div class="tag">모델 예측<b id="pa"></b></div><img id="prediction" alt="모델 예측 마스크"></section><section><div class="tag">전문가 정답<b id="ga"></b></div><img id="truth" alt="전문가 정답 마스크"></section></div>
<div style="position:relative"><div id="views"></div><div id="legend"></div></div>
<footer><button id="play">▶ 재생</button><button id="ed">ED</button><input type="range" aria-label="수축 진행률" min="0" max="100" value="0" id="slider"><button id="es">ES</button><span id="time">0%</span></footer></div><aside id="charts"></aside></div>
<script>
const obj=__DATA__,q=id=>document.getElementById(id),views=Object.entries(obj.data).reverse();
const num=(x,unit)=>x==null?'—':x.toFixed(2)+'<em>'+unit+'</em>';
let selected=views.length===2?'4CH':views[0][0],mode='lv',timer=null,n=Math.max(...views.map(([v,a])=>a.length));
const err=obj.val==null||obj.ref==null?null:Math.abs(obj.val-obj.ref);
q('estimate').innerHTML=num(obj.val,'%');q('ref').innerHTML=num(obj.ref,'%');q('error').innerHTML=num(err,'%p');
q('relative').textContent=err==null||obj.ref<=0?'상대오차율 —':'상대오차율 '+(err*100/obj.ref).toFixed(2)+'%';
q('source').textContent='';
q('method').textContent=(views.length===2?'2CH + 4CH':selected);
if(n===1){q('stats').className='single';[...q('stats').children].slice(1).forEach(c=>c.hidden=true);document.querySelector('footer').hidden=true}
for(const [v,a] of views){const el=document.createElement('section');el.innerHTML='<img alt="'+v+' 분할 영상"><b class="tag">'+v+'</b><span class="count"></span>';q('views').append(el)}
if(views.length<2)q('switch').hidden=true;
if(n<=2){q('play').hidden=true;q('slider').step=100}
function buildCharts(){
 const panel=q('charts');
 const card=title=>{const el=document.createElement('div');el.className='chart-card';const h=document.createElement('h3');h.textContent=title;el.append(h);panel.append(el);return el};
 const bar=(el,label,value,max,color,unit)=>{const row=document.createElement('div');row.className='bar-label';row.textContent=label;const b=document.createElement('b');b.textContent=value.toFixed(2)+' '+unit;row.append(b);el.append(row);const track=document.createElement('div');track.className='bar-track';const fill=document.createElement('div');fill.className='bar-fill';fill.style.width=Math.max(0,Math.min(100,value/max*100))+'%';fill.style.background=color;track.append(fill);el.append(track)};
 const d=obj.fit[0],s=obj.fit[obj.fit.length-1];
 if(Number.isFinite(d)&&Number.isFinite(s)&&d>0&&s>0&&d>=s){const el=card('AI 추정 혈액 용적');bar(el,'이완기 (EDV)',d,d,'#849bb0','mL');bar(el,'수축기 (ESV)',s,d,'#62ead0','mL');bar(el,'1회 박출량 (SV)',d-s,d,'#62ead0','mL')}
 if(Number.isFinite(obj.val)&&obj.val>=0&&obj.val<=100){const el=card('박출률 비교');if(Number.isFinite(obj.ref)&&obj.ref>=0&&obj.ref<=100)bar(el,'CAMUS 기준값',obj.ref,100,'#849bb0','%');bar(el,'AI 추정값',obj.val,100,'#62ead0','%');if(err!==null){const e=document.createElement('div');e.className='bar-label';e.textContent='절대오차';const b=document.createElement('b');b.textContent=err.toFixed(2)+' %p';e.append(b);el.append(e)}}
 const curves=views.filter(([v,a])=>a.length>1&&a.every(f=>Number.isFinite(f.area)));
 if(curves.length){const el=card('좌심실 면적 변화 (cm²)');const max=Math.max(1,...curves.flatMap(([v,a])=>a.map(f=>f.area)));const top=Math.ceil(max/5)*5;const colors={'4CH':'#62ead0','2CH':'#9db8d5'};let svg='<svg viewBox="0 0 300 128" role="img" aria-label="수축 진행률별 AI 분할 좌심실 면적">';for(let i=0;i<=4;i++){const y=10+i*23;svg+=`<line x1="34" x2="290" y1="${y}" y2="${y}" stroke="#314054"/><text x="29" y="${y+3}" text-anchor="end" fill="#dce5ef" font-size="9">${(top*(1-i/4)).toFixed(1)}</text>`}for(const [v,a] of curves){const pts=a.map((f,i)=>`${34+256*i/(a.length-1)},${102-92*f.area/top}`).join(' ');svg+=`<polyline points="${pts}" fill="none" stroke="${colors[v]||'#62ead0'}" stroke-width="2"/>`}svg+='<line id="area-cursor" x1="34" x2="34" y1="10" y2="102" stroke="#f7fafc" stroke-dasharray="3 3"/><text x="34" y="115" fill="#dce5ef" font-size="9">ED</text><text x="290" y="115" text-anchor="end" fill="#dce5ef" font-size="9">ES</text><text x="162" y="125" text-anchor="middle" fill="#dce5ef" font-size="9">수축 진행률</text></svg>';el.insertAdjacentHTML('beforeend',svg);const legend=document.createElement('div');legend.className='chart-legend';for(const [v] of curves){const span=document.createElement('span');span.style.color=colors[v]||'#62ead0';span.textContent='● '+v;legend.append(span)}el.append(legend)}
 panel.hidden=!panel.children.length;q('analysis-layout').classList.toggle('no-charts',panel.hidden);
}
buildCharts();
function active(b,yes){b.classList.toggle('on',yes);b.setAttribute('aria-pressed',String(yes))}
let comparing=false,phase=0,previousView=selected,previousMode=mode;
const hasGT=v=>obj.data[v]?.some(f=>f.gt);
if(!views.some(([v])=>hasGT(v))){
 q('compare').disabled=true;q('compare').textContent='정답 미연결';
}
function render(p){
 active(q('compare'),comparing);
 q('compare').textContent=comparing?'비교 닫기':q('compare').disabled?'정답 미연결':'정답 비교';
 q('pair').hidden=q('match').hidden=!comparing;
 q('views').hidden=comparing;
 document.querySelector('footer').hidden=comparing||n===1;
 q('raw').hidden=comparing;
 if(comparing){
    const frames=obj.data[selected];
    if(!frames[phase?frames.length-1:0].gt)phase=phase?0:1;
    const f=frames[phase?frames.length-1:0],g=f.gt;
    q('prediction').src='data:image/png;base64,'+f[mode];
    q('truth').src='data:image/png;base64,'+g[mode];
    q('pa').textContent=f.area.toFixed(2)+' cm²';
    q('ga').textContent=g.area.toFixed(2)+' cm²';
    q('dice').textContent=selected+' · '+f.phase+'　LV Dice '+(g.dice==null?'—':g.dice.toFixed(4));
    q('gted').disabled=!frames[0].gt;q('gtes').disabled=!frames[frames.length-1].gt;
    q('gted').hidden=q('gtes').hidden=n===1;
    active(q('gted'),!phase);active(q('gtes'),!!phase);
    p=phase*100;
 }

 p=+p;const cursor=q('area-cursor');if(cursor){cursor.setAttribute('x1',34+256*p/100);cursor.setAttribute('x2',34+256*p/100)}q('slider').value=p;q('time').textContent=p+'%';
 let dual=selected==='both',areas=[];
 q('views').classList.toggle('dual',dual);
 for(const b of q('switch').children)active(b,(b.id==='both'?'both':b.textContent)===selected);
 for(const b of q('modes').children)active(b,b.id===mode);
 q('legend').innerHTML=mode==='raw'?'':'<span style="color:#62ead0">● 좌심실 내강</span>'+(mode==='all'?'<span style="color:#ffb74e">● 심근</span><span style="color:#ba9aff">● 좌심방</span>':'');
 views.forEach(([v,a],j)=>{
  const el=q('views').children[j];el.hidden=!(dual||selected===v);if(el.hidden)return;
  const k=Math.round(p*(a.length-1)/100),im=el.querySelector('img');
  if(im.dataset.frame!==mode+k){im.src='data:image/png;base64,'+a[k][mode];im.dataset.frame=mode+k}
  el.querySelector('span').textContent=(n>1?(k===0?'ED  ':k===a.length-1?'ES  ':'')+(k+1)+' / '+a.length:'');
  areas.push(a[k].area)
 });
 q('alabel').textContent=comparing?'예측 좌심실 면적':dual?'좌심실 면적 · cm²':'좌심실 면적';
 q('area').classList.toggle('split',dual);
 q('area').innerHTML=dual?areas.map(x=>x.toFixed(2)).join(' / '):num(areas[0],'cm²');
 q('asub').textContent=dual?'4CH / 2CH':areas[0]==null?'간격 정보 없음':selected+(n>1?(p===0?' · ED':p===100?' · ES':' · 현재 프레임'):'');
}
function pause(){clearInterval(timer);timer=null;q('play').textContent='▶ 재생'}
q('slider').oninput=e=>{pause();render(e.target.value)};q('ed').onclick=()=>{pause();render(0)};q('es').onclick=()=>{pause();render(100)};
q('play').onclick=()=>{if(timer){pause();return}if(+q('slider').value>=100)render(0);
q('play').textContent='Ⅱ 정지';timer=setInterval(()=>{let p=Math.min(100,+q('slider').value+1);render(p);if(p>=100)pause()},35)};
for(const b of q('modes').children)b.onclick=()=>{mode=b.id;render(q('slider').value)};
function closeMatch(){
 comparing=false;selected=previousView;mode=previousMode;
 render(q('slider').value);
}
q('compare').onclick=()=>{
 if(comparing){closeMatch();return}
 pause();previousView=selected;previousMode=mode;
 if(!hasGT(selected))selected=views.find(([v])=>hasGT(v))[0];
 phase=Number(q('slider').value)>50?1:0;
 if(mode==='raw')mode='lv';
 comparing=true;render(phase*100);
};
q('gted').onclick=()=>{phase=0;render(0)};
q('gtes').onclick=()=>{phase=1;render(100)};
for(const b of q('switch').children)b.onclick=()=>{
 const next=b.id==='both'?'both':b.textContent;
 if(comparing&&!hasGT(next))closeMatch();
 selected=next;render(q('slider').value);
};
render(0)
</script></html>"""
