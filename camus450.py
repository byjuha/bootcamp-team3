"""WSL: python camus450.py view  /  python camus450.py build [--pad]
기존 baseline_data를 보존하고, train + val 환자 450명만 새 폴더에 저장한다.
기본 build는 기존 .npy를 그대로 사용한다. --pad는 원본으로 돌아가 픽셀 비율을 보존한다.
"""
import argparse, csv, json, re, tempfile
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlsplit, parse_qs
import numpy as np
import cv2
import SimpleITK as sitk

BASE = Path(__file__).resolve().parent
CACHE = BASE / "baseline_data"
ROOT = BASE / "data/CAMUS/database_nifti"
VIEWS = [('2CH','ED'), ('4CH','ED'), ('2CH','ES'), ('4CH','ES')]
SIZE = 256

def read_csv(name):
    with (CACHE / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def source():
    people = read_csv('patients.csv')
    groups = {r['patient_id']: r['split'] for r in people}
    if len(people) != 500 or len(groups) != 500:
        raise ValueError("기존 환자 명단에 중복 또는 누락이 있습니다.")
    rows = read_csv('manifest.csv')
    by_patient = {}
    arrays = {}
    for split, count in [('train',400), ('val',50), ('test',50)]:
        ids = [pid for pid,g in groups.items() if g == split]
        if len(ids) != count:
            raise ValueError(f"{split} 환자 수를 확인하세요.")
        if split == 'test':
            continue  # 테스트 영상과 마스크는 열지 않는다.
        x,y = (np.load(CACHE / f'{split}_{key}.npy', mmap_mode='r', allow_pickle=False)
               for key in ('images','masks'))
        if x.shape != (count*4,1,SIZE,SIZE) or y.shape != (count*4,SIZE,SIZE):
            raise ValueError(f"{split} 배열 크기를 확인하세요.")
        arrays[split] = (x,y)
        subset = sorted((r for r in rows if r['split']==split), key=lambda r:int(r['index']))
        if [int(r['index']) for r in subset] != list(range(count*4)):
            raise ValueError(f"{split} 인덱스 누락 또는 중복")
        for r in subset:
            pid, view, phase = r['patient_id'],r['view'],r['phase']
            stem = f"{pid}_{view}_{phase}"
            if (groups.get(pid)!=split or not re.fullmatch(r'patient[0-9]+',pid)
                    or r['image']!=stem+'.nii.gz' or r['mask']!=stem+'_gt.nii.gz'):
                raise ValueError(f"환자 또는 파일명 불일치: {stem}")
            record = by_patient.setdefault(pid,{})
            if (view,phase) in record:
                raise ValueError(f"중복 프레임: {stem}")
            record[view,phase] = r
    if len(by_patient)!=450 or any(set(rec)!=set(VIEWS) for rec in by_patient.values()):
        raise ValueError("환자별 2CH/4CH, ED/ES 네 장을 확인하세요.")
    return by_patient, arrays

def original(row):
    def frame(key):
        path = ROOT / row['patient_id'] / row[key]
        a = sitk.GetArrayFromImage(sitk.ReadImage(str(path))).squeeze()
        if a.ndim!=2 or not np.isfinite(a).all():
            raise ValueError(f"잘못된 프레임: {path}")
        return a
    x,y = frame('image'),frame('mask')
    if x.shape!=y.shape or not np.isin(y,[0,1,2,3]).all():
        raise ValueError("원본 영상과 마스크 확인: "+row['image'])
    return x.astype(np.float32),y.astype(np.uint8)

def norm(x):
    x = x - x.min()
    return x / max(float(x.max()),1e-8)

def resize(x,y,pad):
    h,w = x.shape
    ratio = SIZE/max(h,w)
    nw,nh = (max(1,round(w*ratio)),max(1,round(h*ratio))) if pad else (SIZE,SIZE)
    img = norm(cv2.resize(x,(nw,nh),interpolation=cv2.INTER_LINEAR))
    mask = (cv2.resize(y,(nw,nh),interpolation=cv2.INTER_NEAREST)==1).astype(np.uint8)
    top,left = (SIZE-nh)//2,(SIZE-nw)//2
    pads = ((top,SIZE-nh-top),(left,SIZE-nw-left))
    return np.pad(img,pads), np.pad(mask,pads)

def saved(r,arrays):
    i = int(r['index'])
    x,y = arrays[r['split']]
    return x[i,0],y[i]

def build(records,arrays,pad):
    out = BASE / ('train450_pad' if pad else 'train450')
    if out.exists():
        raise FileExistsError(f"기존 결과 보존: {out}")
    with tempfile.TemporaryDirectory(dir=BASE,prefix='.camus-') as tmp:
        folder = Path(tmp)
        X = np.lib.format.open_memmap(folder/'train_images.npy',mode='w+',dtype='float32',shape=(1800,1,SIZE,SIZE))
        Y = np.lib.format.open_memmap(folder/'train_masks.npy',mode='w+',dtype='uint8',shape=(1800,SIZE,SIZE))
        with (folder/'patients.csv').open('w',newline='') as f:
            wr=csv.writer(f)
            wr.writerow(['patient_id','split'])
            wr.writerows((pid,'train') for pid in records)
        with (folder/'manifest.csv').open('w',newline='') as f:
            wr=csv.writer(f)
            wr.writerow(['split','index','patient_id','view','phase','image','mask','lv_pixels_256'])
            for n,(pid,rec) in enumerate(records.items()):
                for j,key in enumerate([('2CH','ED'),('2CH','ES'),('4CH','ED'),('4CH','ES')]):
                    r=rec[key]
                    x,y = resize(*original(r),True) if pad else saved(r,arrays)
                    if not (0<=x.min() and x.max()<=1 and np.isin(y,[0,1]).all() and 0<y.sum()<y.size):
                        raise ValueError(f"값 범위 확인: {r['image']}")
                    i=4*n+j
                    X[i,0],Y[i]=x,y
                    wr.writerow(['train',i,pid,*key,r['image'],r['mask'],int(y.sum())])
                if (n+1)%50==0:
                    print(f"{n+1}/450",flush=True)
        X.flush()
        Y.flush()
        del X,Y
        meta = dict(patients=450,frames=1800,augmentation=False,source='baseline_data train + val',
                    resize='keep pixel ratio + pad' if pad else 'baseline_data direct resize',
                    excluded_test_patients=50)
        (folder/'summary.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
        folder.rename(out)
    print(f"OK: 450 patients, 1800 frames, train only -> {out}")

def get_train_loader(batch_size=8,pad=False):
    from baseline import BaselineDataset
    from torch.utils.data import DataLoader
    path=BASE/('train450_pad' if pad else 'train450')
    return DataLoader(BaselineDataset('train',path),batch_size=batch_size,shuffle=True)

def render(pid,rec,arrays):
    import base64
    def png(img):
        ok,data=cv2.imencode('.png',np.rint(np.clip(img,0,1)*255).astype(np.uint8))
        if not ok: raise RuntimeError("PNG 변환 실패")
        return 'data:image/png;base64,'+base64.b64encode(data).decode()
    items=[]
    for view,phase in VIEWS:
        r=rec[view,phase]
        raw,y=original(r)
        sx,sy=saved(r,arrays)
        dx,dy=resize(raw,y,False)
        px,py=resize(raw,y,True)
        same=np.allclose(sx,dx,atol=1e-6,rtol=1e-5) and np.array_equal(sy,dy)
        items.append(dict(view=view,phase=phase,name=r['image'],same=bool(same),
                          dims=f'{raw.shape[1]} × {raw.shape[0]}',
                          imgs=[png(norm(raw)),png(sx),png(px)],
                          masks=[png(y==1),png(sy),png(py)]))
    return items

HTML = """<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CAMUS 영상 비교</title>
<style>
*{box-sizing:border-box}body{background:#10151b;color:#f6f9ff;font:15px system-ui,sans-serif;margin:0 auto;max-width:1240px;padding:20px}
h1{font-size:22px;margin:4px 0 14px}nav,header{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
nav{position:sticky;top:0;background:#10151bf7;padding:10px 0;z-index:2}
button,select,input{color:inherit;background:#202b38;border:1px solid #415268;border-radius:7px;font:inherit;padding:8px}
button,select,label{cursor:pointer}button:hover{background:#36485e}input{width:102px}
small,#status,figcaption{color:#b2c1cf}header{margin:16px 0 8px}b{color:#5ce4be}strong{color:#ffad71}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
figure{margin:0}figcaption{margin-bottom:6px}canvas{display:block;width:100%;height:clamp(175px,28vw,340px);object-fit:contain;background:black;border-radius:6px}
@media(max-width:640px){.grid{gap:4px}figcaption,small{font-size:11px}body{padding:9px}canvas{height:33vw}}
</style>
<h1>CAMUS 영상 비교</h1>
<nav><button id="prev">이전</button><input id="patient" type="number" min="1" aria-label="환자 번호">
<button id="go">보기</button><button id="next">다음</button>
<select id="filter" aria-label="단면"><option value="">두 단면</option><option>4CH</option><option>2CH</option></select>
<select id="mode" aria-label="표시"><option>영상</option><option>정답 겹치기</option><option>마스크만</option></select></nav>
<div id="status"></div><main></main>
<script>
const ids=__IDS__, $=s=>document.querySelector(s);
let idx=Math.max(0,ids.indexOf("patient0165")), items=[], serial=0;
function display(){
 const main=$('main'); main.replaceChildren();
 for(const item of items){
 if($('#filter').value && item.view!==$('#filter').value) continue;
 const sec=document.createElement("section");
 sec.innerHTML='<header><span>'+item.view+' / '+item.phase+'</span><small>'+item.name+'</small>'+
 (item.same?'<b>원본 재처리와 저장본 일치</b>':'<strong>저장본 불일치 · 확인 필요</strong>')+'</header><div class="grid"></div>';
 main.append(sec);
 ['원본 '+item.dims,'기존 256 × 256','비율 유지 + 패딩'].forEach((title,k)=>{
 const fig=document.createElement('figure');
 fig.innerHTML='<figcaption>'+title+'</figcaption><canvas></canvas>';
 sec.querySelector('.grid').append(fig);
 const c=fig.querySelector('canvas'),ctx=c.getContext('2d'),im=new Image(),mask=new Image(),mode=$('#mode').selectedIndex;
 im.src=item.imgs[k];mask.src=item.masks[k];
 Promise.all([im.decode(),mask.decode()]).then(()=>{
 c.width=im.width;c.height=im.height;
 ctx.drawImage(mode===2?mask:im,0,0);
 if(mode===1){
 const buf=document.createElement('canvas');buf.width=c.width;buf.height=c.height;
 const q=buf.getContext('2d');q.drawImage(mask,0,0);
 const a=q.getImageData(0,0,c.width,c.height);
 for(let i=0;i<a.data.length;i+=4){const d=a.data;d[i+3]=d[i]?102:0;d[i]=5;d[i+1]=235;d[i+2]=164}
 q.putImageData(a,0,0);ctx.drawImage(buf,0,0);
 }
 });
 });
 }
}
async function load(i){
 if(i<0){$('#status').textContent='학습 대상 450명에 포함되지 않은 번호입니다.';return}
 idx=i;const seq=++serial;
 $('#patient').value=Number(ids[i].slice(7));$('#status').textContent='불러오는 중…';items=[];display();
 try{const res=await fetch('/data?id='+ids[i]);const data=await res.json();
 if(seq!==serial)return;if(!res.ok)throw Error(data.error);
 items=data;$('#status').textContent=ids[i]+' · '+(i+1)+' / '+ids.length+' · 원본은 파일의 가로세로 픽셀 비율로 표시';display();
 }catch(e){if(seq===serial)$('#status').textContent=String(e)}
}
$('#prev').onclick=()=>load((idx+ids.length-1)%ids.length);
$('#next').onclick=()=>load((idx+1)%ids.length);
$('#go').onclick=()=>load(ids.findIndex(id=>Number(id.slice(7))===Number($('#patient').value)));
$('#patient').onkeydown=e=>{if(e.key==='Enter')$('#go').click()};
$('#mode').onchange=$('#filter').onchange=display;
load(idx);
</script></html>"""

def view(records,arrays,port):
    page=HTML.replace('__IDS__',json.dumps(sorted(records))).encode()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            u=urlsplit(self.path)
            if self.headers.get('Host','').split(':')[0] not in ('localhost','127.0.0.1'):
                self.send_error(403)
                return
            status=200
            if u.path=='/':
                kind='text/html; charset=utf-8'
                body=page
            elif u.path=='/data':
                pid=parse_qs(u.query).get('id',[''])[0]
                kind='application/json'
                try:
                    body=json.dumps(render(pid,records[pid],arrays)).encode()
                except Exception as exc:
                    status=400
                    body=json.dumps({'error':str(exc)}).encode()
            else:
                self.send_error(404)
                return
            self.send_response(status)
            self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Frame-Options','DENY')
            self.end_headers()
            self.wfile.write(body)
    with HTTPServer(('127.0.0.1',port),Handler) as server:
        print(f"Windows 브라우저에서 http://localhost:{port} 열기 (종료 Ctrl+C)", flush=True)
        try: server.serve_forever()
        except KeyboardInterrupt: pass

if __name__=='__main__':
    p=argparse.ArgumentParser(description='기존 베이스라인 비교 및 학습 450명 저장')
    p.add_argument('action',choices=['view','build'],nargs='?',default='view')
    p.add_argument('--pad',action='store_true',help='build 시 원본 픽셀 비율 보존 + 패딩')
    p.add_argument('--port',type=int,default=8765)
    opt=p.parse_args()
    records,arrays=source()
    if opt.action=='view':
        view(records,arrays,opt.port)
    else:
        build(records,arrays,opt.pad)
