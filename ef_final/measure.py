from pathlib import Path
import argparse, csv, math, re, json
import cv2
import numpy as np

BASE=Path(__file__).resolve().parent
VIEWS=('2CH','4CH')
PHASES=('ED','ES')
N=20

def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def write(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def contour(mask,name):
    cs,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    check(cs and max(map(cv2.contourArea,cs))>=10,name+' missing or too small')
    c=max(cs,key=cv2.contourArea)
    a=np.zeros(mask.shape,'uint8')
    cv2.drawContours(a,[c],-1,1,-1)
    return c[:,0,:].astype(float),a

def bounds(line,center,step,pixel,use_center):
    hits=np.flatnonzero(line)
    check(len(hits)>0,'empty LV section')
    left,right=hits[0],hits[-1]
    multi=(right-left+1-len(hits))*step>1.5*pixel
    # 기존 경고 기준 유지. 중심점이 비어 있으면 기존 폭을 유지하고 검토 표시.
    if use_center and multi and line[center]:
        gaps=np.flatnonzero(line[left:right+1]==0)+left
        before=gaps[gaps<center]
        after=gaps[gaps>center]
        if before.size: left=before[-1]+1
        if after.size: right=after[0]-1
    return left,right,multi,(right-left < hits[-1]-hits[0])

def geometry(y,r,use_center):
    # 정답과 예측은 서로 독립적으로 처리. 패딩 영역을 제거하고 좌표를 mm로 환산한다.
    h,w,t,l=[int(r[k]) for k in ('resized_h','resized_w','pad_top','pad_left')]
    check(0<h<=256 and 0<w<=256 and t==(256-h)//2 and l==(256-w)//2,'padding metadata')
    sp=np.array([float(r['spacing_x'])*int(r['width'])/w,float(r['spacing_y'])*int(r['height'])/h])
    check(np.isfinite(sp).all() and (sp>0).all(),'pixel spacing')
    a=y[t:t+h,l:l+w]
    c,lv=contour(a==1,'LV')
    atr,_=contour(a==3,'LA')
    mm=c*sp
    # LV·LA가 가까운 경계에서 가장 멀리 떨어진 두 지점을 판륜 양 끝으로 근사한다.
    # 아래 허용치는 영상 해상도에 따른 공학적 휴리스틱이다.
    dist=np.array([np.linalg.norm(z-atr*sp,axis=1).min() for z in mm])
    gap=dist.min()/sp.max()
    check(gap<=5,'LV-LA gap > 5 pixels')
    near=mm[dist<=dist.min()+1.1*sp.max()]
    check(len(near)>=2,'valve boundary missing')
    ds=((near[:,None]-near[None,:])**2).sum(2)
    p,q=near[list(np.unravel_index(ds.argmax(),ds.shape))]
    check(np.linalg.norm(p-q)>3*sp.max(),'short valve boundary')
    b=(p+q)/2
    apex=mm[np.linalg.norm(mm-b,axis=1).argmax()]
    length=float(np.linalg.norm(apex-b))
    check(length>5*sp.max(),'short LV axis')
    u=(apex-b)/length
    n=np.array([-u[1],u[0]])
    centers=b+((np.arange(N)+.5)/N)[:,None]*(apex-b)
    # 각 원판의 중앙에서 장축에 수직으로 좌심실 내강 폭을 측정한다.
    step=sp.min()/4
    count=math.ceil(np.linalg.norm(sp*[w,h])/step)
    check(count<50000,'invalid spacing ratio')
    s=np.arange(-count,count+1)*step
    points=(centers[:,None,:]+s[None,:,None]*n)/sp
    lines=cv2.remap(lv,points.astype('float32'),None,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
    width=[]; segments=[]; flags=[]
    if gap>2: flags.append('valve_gap')
    if lv[[0,-1]].any() or lv[:,[0,-1]].any(): flags.append('LV_border')
    changed=[]
    for disc,(center,line) in enumerate(zip(centers,lines),1):
        left,right,multi,adjusted=bounds(line,count,step,sp.max(),use_center)
        if multi: flags.append('multiple_intersections')
        if not line[count]: flags.append('off_axis')
        if adjusted: changed.append(str(disc))
        lo,hi=s[left]-step/2,s[right]+step/2
        width.append(hi-lo)
        segments.append([center+lo*n,center+hi*n])
    def pix(x):
        return np.rint(np.asarray(x)/sp+[l,t]).astype(int)
    return dict(changed=changed,length=length,width=np.array(width),segments=pix(segments),axis=pix([b,apex]),
                valve=pix([p,q]),flags=sorted(set(flags)),area=float(lv.sum()*sp.prod()/100))

def volume(a,b):
    # mm³ → mL. 양 단면 장축 중 긴 값을 원판 전체 높이로 사용한다.
    return float(np.pi/4*np.dot(a['width'],b['width'])*max(a['length'],b['length'])/N/1000)

def estimate(frames):
    vols={phase:volume(frames['2CH',phase],frames['4CH',phase]) for phase in PHASES}
    ed,es=vols['ED'],vols['ES']
    check(np.isfinite([ed,es]).all() and ed>0 and es>0,'invalid volume')
    return dict(edv_ml=ed,esv_ml=es,ef_pct=100*(ed-es)/ed)

def cfg_ref(raw,pid):
    # 배포본에 따른 차이를 허용한다. 두 cfg가 충돌하면 단일 기준으로 사용하지 않는다.
    values=[]
    for view in VIEWS:
        path=raw/pid/f'Info_{view}.cfg'
        if not path.is_file(): continue
        d={}
        for line in path.read_text(encoding='utf-8-sig',errors='replace').splitlines():
            m=re.match(r'^\s*([A-Za-z_ ]+?)\s*[:=]\s*([-+]?\d+(?:[.,]\d+)?)',line)
            if m:
                d[re.sub('[^a-z]','',m[1].lower())]=float(m[2].replace(',','.'))
        ed,es=d.get('lvedv'),d.get('lvesv')
        ef=d.get('lvef',d.get('ef'))
        if ef is not None and 1<ef<=100: values.append((ef,'cfg_EF'))
        elif ed and es and 0<es<ed: values.append((100*(ed-es)/ed,'cfg_volumes'))
    if not values: return None,'unavailable'
    if len(values)==2 and abs(values[0][0]-values[1][0])>0.01: return None,'cfg_disagreement'
    return values[0]

