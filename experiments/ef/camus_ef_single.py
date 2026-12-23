"""CAMUS용 교육·연구 데모. 자동 장축과 20개 원형 원판으로 추정한 값이며 진단용이 아니다.
python experiments/ef/camus_ef_single.py --split val --view 4CH
기하학 참고: Lang et al., JASE 2015, doi:10.1016/j.echo.2014.10.003
"""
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

def geometry(y,r):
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
    for center,line in zip(centers,lines):
        hits=np.flatnonzero(line)
        check(len(hits)>0,'empty LV section')
        if (hits[-1]-hits[0]+1-len(hits))*step>1.5*sp.max(): flags.append('multiple_intersections')
        if not line[count]: flags.append('off_axis')
        lo,hi=s[hits[0]]-step/2,s[hits[-1]]+step/2
        width.append(hi-lo)
        segments.append([center+lo*n,center+hi*n])
    def pix(x):
        return np.rint(np.asarray(x)/sp+[l,t]).astype(int)
    return dict(length=length,width=np.array(width),segments=pix(segments),axis=pix([b,apex]),
                valve=pix([p,q]),flags=sorted(set(flags)),area=float(lv.sum()*sp.prod()/100))

def volume(g):
    """Single-plane Simpson 근사. D와 L은 mm, 부피는 mL."""
    return float(np.pi/4*np.sum(np.square(g['width']))*g['length']/N/1000)

def estimate(ed_frame,es_frame):
    ed,es=volume(ed_frame),volume(es_frame)
    check(np.isfinite([ed,es]).all() and ed>0 and es>0,'invalid volume')
    return dict(edv_ml=ed,esv_ml=es,ef_pct=100*(ed-es)/ed)

def estimate_pair(ed_mask,es_mask,ed_row,es_row):
    """같은 환자·단면의 ED, ES 예측 마스크 두 장과 전처리 메타데이터만 사용."""
    check(ed_row['patient_id']==es_row['patient_id'],'patient mismatch')
    check(ed_row['view']==es_row['view'] and ed_row['view'] in VIEWS,'view mismatch')
    check((ed_row['phase'],es_row['phase'])==PHASES,'expected ED then ES')
    for y in (ed_mask,es_mask):
        check(y.shape==(256,256) and np.isin(y,[0,1,2,3]).all(),'expected multiclass masks')
    a,b=geometry(ed_mask,ed_row),geometry(es_mask,es_row)
    result=estimate(a,b)
    result['flags']=sorted(set(a['flags']+b['flags']))
    if result['esv_ml']>=result['edv_ml']:
        result['flags'].append('ESV_ge_EDV')
    return result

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

def draw(x,y,g,title):
    img=cv2.cvtColor(np.rint(np.clip(x,0,1)*255).astype('uint8'),cv2.COLOR_GRAY2BGR)
    cs,_=cv2.findContours((y==1).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img,cs,-1,(65,255,165),1)
    if g is not None:
        for seg in g['segments']: cv2.line(img,*seg,(255,171,64),1)
        cv2.line(img,*g['axis'],(0,255,255),2)
        cv2.line(img,*g['valve'],(122,82,255),2)
    band=np.full((28,256,3),26,np.uint8)
    cv2.putText(band,title,(6,19),cv2.FONT_HERSHEY_SIMPLEX,.48,(230,235,241),1,cv2.LINE_AA)
    return np.vstack([band,img])

def run(root,raw,part,view):
    check(view in VIEWS,"invalid view")
    model=root/'multiclass_lv_runs/aug2/unet'
    folder=root/'multiclass4/aug2'
    rr=[r for r in read(folder/'manifest.csv') if r['split']==part]
    log=read(model/f'{part}_frames.csv')
    pred=np.load(model/f'{part}_pred.npy',mmap_mode='r',allow_pickle=False)
    gt=np.load(folder/f'{part}_masks.npy',mmap_mode='r',allow_pickle=False)
    x=np.load(root/'camus_preprocessed'/f'{part}_images.npy',mmap_mode='r',allow_pickle=False)
    n=len(rr)
    check(n==len(log) and pred.shape==gt.shape==(n,256,256)
          and x.shape==(n,1,256,256),'array/manifest mismatch')
    ids={}
    for i,(r,q) in enumerate(zip(rr,log)):
        if r['view']!=view:
            continue
        pid=r['patient_id']
        key=(view,r['phase'])
        check(re.fullmatch('patient[0-9]+',pid) and pid==q['patient_id'] and '_'.join(key)==q['group']
              and int(r['index'])==i==int(q['index']),f'manifest mismatch {i}')
        check(key not in ids.setdefault(pid,{}),'duplicate frame')
        check(np.isin(pred[i],[0,1,2,3]).all() and np.isin(gt[i],[0,1,2,3]).all(),'unexpected mask classes')
        a,b=pred[i]==1,gt[i]==1
        dice=2*(a&b).sum()/max(1,a.sum()+b.sum())
        check(abs(float(q['lv'])-dice)<1e-5,f'wrong prediction or GT at index {i}')
        ids[pid][key]=i
    check(ids and all(set(v)=={(view,p) for p in PHASES} for v in ids.values()),'patient pairing error')
    out=model/'ef_single'/part/view
    previews=out/'previews'
    previews.mkdir(parents=True,exist_ok=True)
    result=[]; detail=[]
    for pid,indices in sorted(ids.items()):
        ef,source=cfg_ref(raw,pid)
        row=dict(patient_id=pid,view=view,reference_source=source,reference_ef_pct=ef)
        flags=[]; panels=[]
        for label,masks in [('pred',pred),('gt',gt)]:
            frames={}; tiles=[]
            for phase in PHASES:
                k=view,phase
                i=indices[k]
                f=dict(patient_id=pid,source=label,view=view,phase=phase,index=i)
                try:
                    g=geometry(masks[i],rr[i]);frames[k]=g
                    f.update(length_mm=g['length'],area_cm2=g['area'],status='|'.join(g['flags']) or 'ok')
                    flags.extend(f'{label}_{view}_{phase}_{s}' for s in g['flags'])
                except ValueError as e:
                    g=None
                    f['status']=str(e)
                    flags.append(f'{label}_{view}_{phase}_{e}')
                detail.append(f)
                tiles.append(draw(x[i,0],masks[i],g,f"{label.upper()}  {view} {phase}"+('  CHECK' if g is None else '')))
            panels.append(np.hstack(tiles))
            if len(frames)==2:
                vals=estimate(frames[view,'ED'],frames[view,'ES'])
                row.update({label+'_'+k:v for k,v in vals.items()})
                if vals['esv_ml']>=vals['edv_ml']: flags.append(label+'_ESV_ge_EDV')
        for ref in ('reference','gt'):
            refval=row.get(ref+'_ef_pct')
            if refval is not None and 'pred_ef_pct' in row:
                err=row['pred_ef_pct']-refval
                row[f'error_vs_{ref}_pp']=err
                row[f'abs_error_vs_{ref}_pp']=abs(err)
        row['review']='; '.join(flags) or 'ok'
        result.append(row)
        check(cv2.imwrite(str(previews/(pid+'.png')),np.vstack(panels)),'image save failed')
    write(out/'patients.csv',result)
    write(out/'geometry.csv',detail)
    summary={'method':'single_plane','view':view,'split':part,'patients':len(result),'pred_calculated':sum('pred_ef_pct' in r for r in result),
             'flagged_for_review':sum(r['review']!='ok' for r in result)}
    for key in ('reference','gt'):
        col=f'error_vs_{key}_pp'
        e=np.array([r[col] for r in result if col in r])
        summary['vs_'+key]=dict(n=len(e),mae_pp=float(abs(e).mean()) if len(e) else None,
                               bias_pp=float(e.mean()) if len(e) else None,
                               rmse_pp=float(np.sqrt((e**2).mean())) if len(e) else None)
    text=json.dumps(summary,indent=2)
    (out/'summary.json').write_text(text,encoding='utf-8')
    print(text)
    print('vs_reference = CAMUS cfg | vs_gt = same formula on expert masks')
    print('All calculable pairs included, including flagged estimates. Inspect previews.')
    print(out)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',choices=['val','test'],default='val')
    p.add_argument('--root',type=Path,default=BASE/'camus_400_50_50')
    p.add_argument('--raw',type=Path,default=BASE/'data/CAMUS/database_nifti')
    p.add_argument('--view',choices=['2CH','4CH','both'],default='4CH')
    args=p.parse_args()
    try:
        for v in (VIEWS if args.view=='both' else [args.view]):
            run(args.root,args.raw,args.split,v)
    except (OSError,ValueError,KeyError) as e:
        raise SystemExit(f'실행 오류: {e}')
