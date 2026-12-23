"""CAMUS 400/50/50 · 기본 및 증강 3종의 다중 클래스 마스크와 오프라인 뷰어.
C:/bootcamp/prepare_multiclass4.py 로 저장 후 python prepare_multiclass4.py
이미지는 기존 배열을 사용한다. load_pair("aug3","train")으로 영상과 새 마스크를 읽는다.
"""
import argparse
import json
import shutil
import csv
from pathlib import Path
import re
import cv2
import numpy as np
import SimpleITK as sitk

BASE = Path(__file__).resolve().parent
GROUPS = [('2CH','ED'),('2CH','ES'),('4CH','ED'),('4CH','ES')]
# OpenCV BGR
COLORS = np.array([[0,0,0],[170,222,48],[60,166,255],[255,137,149]],np.uint8)

def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def convert(raw,r,old):
    pid=r['patient_id']
    name=f"{pid}_{r['view']}_{r['phase']}_gt.nii.gz"
    check(r['mask']==name, f"manifest의 마스크 파일명 불일치 {name}")
    path=raw/pid/name
    if not path.is_file():
        raise FileNotFoundError(f"원본 정답이 필요합니다. --raw 경로 확인: {path}")
    a=sitk.GetArrayFromImage(sitk.ReadImage(str(path)))
    if a.ndim==3 and a.shape[0]==1:
        a=a[0]
    h,w,nh,nw,t,l=[int(r[k]) for k in ('height','width','resized_h','resized_w','pad_top','pad_left')]
    check(a.shape==(h,w) and np.isin(a,[0,1,2,3]).all(),f"원본 크기 또는 레이블 오류 {name}")
    check(0<nh<=256 and 0<nw<=256 and t==(256-nh)//2 and l==(256-nw)//2,f"패딩 정보 오류 {name}")
    out=np.zeros((256,256),np.uint8)
    out[t:t+nh,l:l+nw]=cv2.resize(a.astype(np.uint8),(nw,nh),interpolation=cv2.INTER_NEAREST)
    check(np.array_equal(out==1,old) and old.sum()==int(r['lv_pixels']),f"기존 LV와 불일치 {name}")
    return out

def render(x,y):
    gray=cv2.cvtColor(np.rint(255*x).astype(np.uint8),cv2.COLOR_GRAY2BGR)
    mask=COLORS[y]
    overlay=gray.copy()
    fg=y!=0
    overlay[fg]=cv2.addWeighted(gray,0.55,mask,0.45,0)[fg]
    for k in (1,2,3):
        lines,_=cv2.findContours((y==k).astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay,lines,-1,COLORS[k].tolist(),1)
    gap=np.full((256,6,3),24,np.uint8)
    return np.hstack([gray,gap,mask,gap,overlay])

FOLDERS={'baseline':'camus_preprocessed','aug1':'camus_aug1',
         'aug2':'camus_aug2_balanced','aug3':'camus_aug3_balanced_sigma05'}
SIZES={'train':1600,'val':200,'test':200}
ROOT=BASE/'camus_400_50_50'
DEST='multiclass4'

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def image_path(root,stage,part):
    return root/FOLDERS[stage if part=='train' else 'baseline']/f'{part}_images.npy'

def array(path):
    return np.load(path,mmap_mode='r',allow_pickle=False)

def load_pair(stage,part,root=ROOT):
    """입력 float32 [N,1,256,256], 정답 uint8 [N,256,256] (0~3)."""
    root=Path(root)
    check(stage in FOLDERS and part in SIZES,'stage 또는 split 오류')
    check((root/DEST/'complete.json').is_file(),'먼저 데이터셋을 생성하세요.')
    return array(image_path(root,stage,part)),array(root/DEST/stage/f'{part}_masks.npy')

def key(r):
    return r['patient_id'],r['view'],r['phase']

def ordered(rows,part):
    rr=sorted((r for r in rows if r['split']==part),key=lambda r:int(r['index']))
    ids={r['patient_id'] for r in rr}
    check(all(re.fullmatch('patient[0-9]+',p) for p in ids),'환자 ID 오류')
    check(len(ids)*4==SIZES[part] and [int(r['index']) for r in rr]==list(range(SIZES[part]))
          and {key(r) for r in rr}=={(p,v,s) for p in ids for v,s in GROUPS},part+' 인덱스 또는 환자 구성 오류')
    return rr

def rotate(a,angle):
    if not angle:
        return a
    mat=cv2.getRotationMatrix2D((127.5,127.5),angle,1.)
    return cv2.warpAffine(a,mat,(256,256),flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT,borderValue=0)

def preview(folder,stage,part,x,y,rows):
    frames={key(r):i for i,r in enumerate(rows)}
    for pid in sorted({r['patient_id'] for r in rows}):
        panels=[]
        for view,phase in GROUPS:
            i=frames[pid,view,phase]
            r=rows[i]
            left=np.full((256,124,3),24,np.uint8)
            lines=[view+' / '+phase,f"rot {float(r.get('rotation_deg',0)):+.1f}",
                   'B/C '+('on' if int(r.get('bc_applied',0)) else 'off'),
                   f"blur {float(r.get('blur_sigma',0)):.2f}"]
            for j,line in enumerate(lines):
                cv2.putText(left,line,(6,82+j*31),cv2.FONT_HERSHEY_SIMPLEX,.51,(230,230,230),1,cv2.LINE_AA)
            panels.extend([np.hstack([left,render(x[i,0],y[i])]),np.full((6,904,3),24,np.uint8)])
        path=folder/f'{stage}_{part}_{pid}.jpg'
        check(cv2.imwrite(str(path),np.vstack(panels),[cv2.IMWRITE_JPEG_QUALITY,91]),str(path))

def viewer(out,parts):
    data={s:sorted({r['patient_id'] for r in rr}) for s,rr in parts.items()}
    page="""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>CAMUS · 4개 데이터셋</title>
<style>
body{background:#14181b;color:#f0f6fa;max-width:904px;margin:15px auto;font:16px system-ui}
header{position:sticky;top:0;background:#14181b;padding:12px 0}
button,select{background:#253848;color:white;padding:9px;border:none;border-radius:6px;font:inherit;cursor:pointer}
nav{display:flex;gap:7px;align-items:center;flex-wrap:wrap}p{font-size:14px}
div{display:grid;grid-template-columns:124fr 256fr 262fr 262fr;text-align:center;color:#ccdae2}
img{width:100%;display:block}small{color:#b3c6d4}</style>
<header><nav><b>CAMUS · 정답</b>
<select id="ds"><option value="baseline">Baseline</option><option value="aug1">개선 1</option>
<option value="aug2">개선 2</option><option value="aug3">개선 3</option></select>
<select id="part"><option value="train">훈련</option><option value="val">검증</option><option value="test">테스트</option></select>
<button onclick="move(-1)">이전</button><select id="pid"></select><button onclick="move(1)">다음</button></nav>
<p>0 배경　<b style="color:#30deaa">1 좌심실 내강</b>　<b style="color:#ffa63c">2 좌심실 심근</b>　<b style="color:#9589ff">3 좌심방</b></p>
<p id="msg"></p><div><span>단면 / 시점</span><span>입력 영상</span><span>정답</span><span>겹쳐 보기</span></div></header>
<img id="im" alt="2CH·4CH의 ED와 ES"><small>전문가 정답 영상입니다. 로컬에서만 열람하세요.</small>
<script>
const ids=DATA_IDS,el=id=>document.getElementById(id),d=el('ds'),s=el('part'),p=el('pid');
function show(){
 const tag=s.value==='train'?d.value:'baseline';
 el('im').src='previews/'+tag+'_'+s.value+'_'+p.value+'.jpg';
 el('msg').textContent=(p.selectedIndex+1)+' / '+p.length+'명 · '+(s.value==='train'?'rot 회전각 · B/C 밝기와 대비 · blur 표준편차':'네 실험이 같은 비증강 영상과 정답을 사용합니다.');
}
function reset(){p.replaceChildren(...ids[s.value].map(id=>new Option(id,id)));show()}
function move(n){p.selectedIndex=(p.selectedIndex+n+p.length)%p.length;show()}
d.onchange=p.onchange=show;s.onchange=reset;reset()
</script></html>"""
    (out/'index.html').write_text(page.replace('DATA_IDS',json.dumps(data)),encoding='utf-8')

def build(root,raw,previews=True):
    root,raw=Path(root),Path(raw)
    base=root/FOLDERS['baseline']
    out=root/DEST
    check(raw.is_dir(),f'원본 GT 경로 확인: {raw}')
    check(not out.exists(),f'기존 결과 보호를 위해 중단합니다. 다시 만들려면 기존 폴더 이름을 바꾸세요: {out}')
    table=read(base/'manifest.csv')
    parts={s:ordered(table,s) for s in SIZES}
    check(len(table)==2000 and len({r['patient_id'] for r in table})==500,'환자 중복 또는 행 수 오류')
    train={'baseline':parts['train']}
    for stage,folder in list(FOLDERS.items())[1:]:
        rr=ordered(read(root/folder/'manifest.csv'),'train')
        for r,q in zip(rr,train['baseline']):
            check(key(r)==key(q) and r['mask']==q['mask'] and abs(float(r['rotation_deg']))<=15,
                  f"{stage} 증강 순서 또는 각도 오류 {r['index']}")
        train[stage]=rr
    for stage in FOLDERS:
        for part,n in SIZES.items():
            x=array(image_path(root,stage,part))
            check(x.shape==(n,1,256,256) and x.dtype==np.float32,f'{stage}/{part} 영상 형식 오류')
    out.mkdir()
    if previews:
        (out/'previews').mkdir()
    summary=[]
    for stage,folder in FOLDERS.items():
        dest=out/stage
        dest.mkdir()
        records=[]
        for part,n in SIZES.items():
            shared=stage!='baseline' and part!='train'
            rows=train[stage] if part=='train' else parts[part]
            original=root/FOLDERS['baseline' if shared else stage]/f'{part}_masks.npy'
            old=array(original)
            check(old.shape==(n,256,256),f'기존 마스크 형식 오류 {original}')
            target=dest/f'{part}_masks.npy'
            common=out/'baseline'/target.name
            if shared:
                shutil.copyfile(common,target)
            else:
                y=np.lib.format.open_memmap(target,mode='w+',dtype=np.uint8,shape=old.shape)
                if stage!='baseline':
                    source=array(common)
                for i,r in enumerate(rows):
                    if stage=='baseline':
                        y[i]=convert(raw,r,old[i])
                    else:
                        # 기존 영상에 쓰인 각도만 적용한다. 밝기, 대비, 블러는 마스크에 적용하지 않는다.
                        y[i]=rotate(source[i],float(r['rotation_deg']))
                    if (i+1)%400==0:
                        print(stage,part,i+1,'/',n,flush=True)
                y.flush()
                del y
            masks=array(target)
            check(masks.shape==old.shape and masks.dtype==np.uint8,'마스크 저장 오류')
            counts=np.zeros(4,dtype=int)
            border=0
            for i,r in enumerate(rows):
                a=masks[i]
                check(np.array_equal(a==1,old[i]) and int(old[i].sum())==int(r['lv_pixels']),
                      f"기존 LV 마스크와 불일치: {stage}/{part}/{i}")
                nums=np.bincount(a.ravel(),minlength=4)
                check(len(nums)==4,'클래스 범위 오류')
                counts+=(nums>0)
                touch=bool(a[[0,-1]].any() or a[:,[0,-1]].any())
                border+=int(touch)
                records.append(dict(r,rotation_deg=r.get('rotation_deg',0),bc_applied=r.get('bc_applied',0),
                    contrast_alpha=r.get('contrast_alpha',1),brightness_beta=r.get('brightness_beta',0),
                    blur_applied=r.get('blur_applied',0),blur_sigma=r.get('blur_sigma',0),
                    images_path='../../'+image_path(root,stage,part).relative_to(root).as_posix(),
                    multiclass_path=target.name,myocardium_pixels=int(nums[2]),la_pixels=int(nums[3]),
                    touches_border=int(touch)))
            check((counts>0).all(),f'{stage}/{part} 클래스 누락')
            summary.append(dict(stage=stage,split=part,frames=n,lv_matched=n,lv_frames=counts[1],
                       myocardium_frames=counts[2],la_frames=counts[3],border_frames=border))
            print(f'{stage}/{part} | LV 일치 {n}/{n} | 심근 {counts[2]} | 좌심방 {counts[3]} | 경계 접촉 {border}',flush=True)
            if previews and not shared:
                preview(out/'previews',stage,part,array(image_path(root,stage,part)),masks,rows)
        # 증강 훈련 행에만 있는 열은 검증·테스트 행에서 공란으로 둔다.
        write(dest/'manifest.csv',records)
    write(out/'summary.csv',summary)
    if previews:
        viewer(out,parts)
    (out/'complete.json').write_text(json.dumps({'labels':['background','LV cavity','LV myocardium','LA'],
        'frames_per_dataset':SIZES,'previews':previews},indent=2),encoding='utf-8')
    print('완료',out/('index.html' if previews else 'summary.csv'))
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',type=Path,default=BASE/'data/CAMUS/database_nifti')
    parser.add_argument('--no-preview',action='store_true',help='마스크와 CSV만 생성')
    args=parser.parse_args()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    try:
        build(ROOT,args.raw,not args.no_preview)
    except (OSError,ValueError,KeyError,RuntimeError) as exc:
        raise SystemExit(f'생성 오류: {exc}')
