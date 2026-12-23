"""CAMUS 검증 전용. python experiments/ef/camus_ef_audit.py. 교육용, 임상 진단용이 아님."""
from pathlib import Path
import argparse, csv, math, re, json
import cv2
import numpy as np

BASE=Path(__file__).resolve().parents[2]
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

def geometry(y,r,use_center,native=False):
    # 정답과 예측은 서로 독립적으로 처리. 패딩 영역을 제거하고 좌표를 mm로 환산한다.
    h,w,t,l=[int(r[k]) for k in ('resized_h','resized_w','pad_top','pad_left')]
    if native:
        check((h,w)==y.shape and t==l==0,"native shape")
    else:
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

import SimpleITK as sitk

def selftest():
    # 타원기둥 2개. 장축은 동일하고 ES 두 지름을 각각 절반으로 설정한다.
    f={(v,p):dict(length=80.,width=np.full(N,d*(1 if p=='ED' else .5)))
       for v,d in zip(VIEWS,[40.,60.]) for p in PHASES}
    z=estimate(f)
    check(np.isclose(z['edv_ml'],math.pi*20*30*80/1000) and np.isclose(z['ef_pct'],75),'cylinder')
    f={}; truth=[]
    for p,k in zip(PHASES,[1,.75]):
        for v,w in zip(VIEWS,[48,40]):
            a=np.zeros((360,300),np.uint8)
            cv2.ellipse(a,(150,230),(int(w*k),int(160*k)),0,180,360,1,-1)
            a[231:300,150-int(w*k):151+int(w*k)]=3
            f[v,p]=geometry(a,native_meta(a,.5,.4),True,True)
        truth.append(2*math.pi/3*24*20*64*k**3/1000)
    z=estimate(f)
    exact=100*(1-.75**3)
    check(all(abs(z[key]/val-1)<.06 for key,val in zip(('edv_ml','esv_ml'),truth))
          and abs(z['ef_pct']-exact)<2,'ellipsoid regression')
    print(f"Self-test | cylinder EF 75% PASS | half-ellipsoid EF {z['ef_pct']:.4f}% vs {exact:.4f}%")

def native_meta(a,sx,sy):
    h,w=a.shape
    return dict(height=h,width=w,resized_h=h,resized_w=w,pad_top=0,pad_left=0,spacing_x=sx,spacing_y=sy)

def load_mask(path):
    check(path.is_file(),str(path))
    img=sitk.ReadImage(str(path))
    a=sitk.GetArrayFromImage(img)
    if a.ndim==3 and a.shape[0]==1: a=a[0]
    check(a.ndim==2 and np.isin(a,[0,1,2,3]).all(),'unexpected mask')
    return a.astype(np.uint8),img.GetSpacing()[:2]

def stats(xs):
    a=np.asarray(xs,float)
    if not a.size: return dict(n=0)
    return dict(n=len(xs),bias_pp=float(a.mean()),mae_pp=float(abs(a).mean()),
        rmse_pp=float(np.sqrt((a*a).mean())),median_pp=float(np.median(a)),
        positive=int(sum(a>1e-6)),negative=int(sum(a< -1e-6)),zero=int(sum(abs(a)<=1e-6)))

def run(root,raw):
    folder=root/'multiclass4/aug2'
    model=root/'multiclass_lv_runs/aug2/unet'
    out=model/'ef_audit/val'
    rows=[r for r in read(folder/'manifest.csv') if r['split']=='val']
    gt=np.load(folder/'val_masks.npy',mmap_mode='r',allow_pickle=False)
    check(len(rows)==200 and gt.shape==(200,256,256),'expected val masks 200x256x256')
    check(raw.is_dir(),f'raw folder missing: {raw}')
    groups={}
    for i,r in enumerate(rows):
        pid=r['patient_id']; k=r['view'],r['phase']
        check(re.fullmatch('patient[0-9]+',pid) and int(r['index'])==i and k not in groups.setdefault(pid,{}),'manifest index/ID error')
        groups[pid][k]=i
    keys={(v,p) for v in VIEWS for p in PHASES}
    check(len(groups)==50 and all(set(g)==keys for g in groups.values()),'patient pairing')
    prev=model/'ef_biplane_center/val/center/patients.csv'
    saved={r['patient_id']:r for r in read(prev)} if prev.exists() else {}
    result=[]; details=[]
    for pid,idx in sorted(groups.items()):
        ref,source=cfg_ref(raw,pid)
        row=dict(patient_id=pid,reference_ef_pct=ref,source=source)
        frames={'native':{},'padded':{}}
        for (v,p),i in sorted(idx.items()):
            r=rows[i]
            d=dict(patient_id=pid,view=v,phase=p,index=i)
            for name in frames:
                try:
                    if name=='native':
                        a,(sx,sy)=load_mask(raw/pid/f'{pid}_{v}_{p}_gt.nii.gz')
                        meta=native_meta(a,sx,sy)
                        h,w,t,l=[int(r[m]) for m in ('resized_h','resized_w','pad_top','pad_left')]
                        scaled=np.zeros((256,256),np.uint8)
                        scaled[t:t+h,l:l+w]=cv2.resize(a,(w,h),interpolation=cv2.INTER_NEAREST)
                        d['different_pixels']=int(np.count_nonzero(scaled!=gt[i]))
                        d['grid_match']=a.shape==(int(r['height']),int(r['width'])) and bool(np.allclose([sx,sy],[float(r['spacing_x']),float(r['spacing_y'])],rtol=1e-4))
                    else:
                        a,meta=gt[i],r
                    g=geometry(a,meta,True,name=='native')
                    frames[name][v,p]=g
                    d[name+'_length_mm']=g['length']
                    d[name+'_flags']='|'.join(g['flags']) or 'ok'
                except (ValueError,RuntimeError,OSError,cv2.error) as exc:
                    d[name+'_error']=str(exc)[:240]
            details.append(d)
        for name,f in frames.items():
            if len(f)==4:
                z=estimate(f)
                row.update({name+'_'+k:x for k,x in z.items()})
                if ref is not None: row[name+'_error_pp']=z['ef_pct']-ref
        if 'padded_ef_pct' in row and 'native_ef_pct' in row:
            row['resize_delta_pp']=row['padded_ef_pct']-row['native_ef_pct']
        old=saved.get(pid,{}).get('gt_ef_pct')
        if old and 'padded_ef_pct' in row:
            row['replay_delta_pp']=row['padded_ef_pct']-float(old)
        result.append(row)
        if len(result)%10==0: print('Patients',len(result),'/ 50',flush=True)
    out.mkdir(parents=True,exist_ok=True)
    write(out/'patients.csv',result);write(out/'frames.csv',details)
    pairs=[r for r in result if 'resize_delta_pp' in r and 'native_error_pp' in r]
    diff=[abs(r['replay_delta_pp']) for r in result if 'replay_delta_pp' in r]
    summary=dict(paired=len(pairs),total=50,frames=200,
        exact_mask_matches=sum(d.get('different_pixels')==0 for d in details),
        grid_matches=sum(d.get('grid_match',False) for d in details),
        replay_n=len(diff),max_replay_difference_pp=max(diff,default=None),
        native_minus_cfg=stats([r['native_error_pp'] for r in pairs]),
        padded_minus_cfg=stats([r['padded_error_pp'] for r in pairs]),
        padded_minus_native=stats([r['resize_delta_pp'] for r in pairs]))
    summary['checks_complete']=bool(len(pairs)==len(diff)==50 and max(diff)<1e-5 and summary['exact_mask_matches']==summary['grid_matches']==200)
    text=json.dumps(summary,indent=2)
    (out/'summary.json').write_text(text,encoding='utf-8')
    print(text);print(out)
    if not summary['checks_complete']:
        print('CHECK input consistency, frames.csv and patients.csv before interpreting results.')
        for d in details:
            if 'native_error' in d or 'padded_error' in d:
                print(d);break

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',type=Path,default=BASE/'data/CAMUS/database_nifti')
    parser.add_argument('--root',type=Path,default=BASE/'camus_400_50_50')
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    selftest()
    if not args.self_test: run(args.root,args.raw)
