"""Local CAMUS study input, measurements and overlays. No training or disk writes."""
import re,tempfile,hashlib,json
from pathlib import Path
import cv2
import numpy as np
from engine import ROOT,RAW,HOME,MODEL,OUT,VIEWS,load_frames,matched,seqpaths,analyze,ef,prepare
from measure import read,geometry,volume,check
from network import infer

MASKS=ROOT/'multiclass4/baseline'
MANIFEST=MASKS/'manifest.csv'
ATTENTION=MODEL.parent.parent/'attention/model.pt'
WEIGHTS={'U-Net':MODEL,'Attention U-Net':ATTENTION}
COLORS=[(30,224,186),(255,183,78),(174,146,255)]
def valrows():
    if not MANIFEST.is_file():return {}
    patients={}
    for r in read(MANIFEST):
        if r['split']=='val' and re.fullmatch('patient[0-9]+',r['patient_id']):
            patients.setdefault(r['patient_id'],{})[r['view'],r['phase']]=r
    return patients

def local(pid,rows,log):
    images=np.load(ROOT/'camus_preprocessed/val_images.npy',mmap_mode='r',allow_pickle=False)
    masks=np.load(MASKS/'val_masks.npy',mmap_mode='r',allow_pickle=False)
    data={}
    for v,p in seqpaths(pid).items():
        idx=[int(rows[v,ph]['index']) for ph in ('ED','ES')]
        x,r=matched(p,rows[v,'ED'],[images[j,0] for j in idx],log,v)
        data[v]=(x,r,{0:masks[idx[0]],len(x)-1:masks[idx[1]]})
    return data

def uploaded(files):
    check(len(files) in (1,2,4),'한 장, 같은 단면 ED·ES, 두 시퀀스 또는 ED·ES 네 장을 선택하세요.')
    inputs={};ids=set()
    with tempfile.TemporaryDirectory() as d:
        for j,u in enumerate(files):
            if len(files)==1 and u.name.lower().endswith(('.jpg','.jpeg','.png')):
                a=cv2.imdecode(np.frombuffer(u.getvalue(),np.uint8),cv2.IMREAD_GRAYSCALE)
                check(a is not None,'이미지를 읽지 못했습니다.')
                x,r=prepare(a[None],(1,1));r['no_scale']=True
                return {'영상':(x,r,{})}
            m=re.fullmatch(r'(patient[0-9]+)_(2CH|4CH)_(ED|ES|half_sequence)\.nii\.gz',u.name)
            check(m,'CAMUS 원본 파일명을 사용하세요. _gt 마스크는 입력에서 제외하세요.')
            pid,v,ph=m.groups();ids.add(pid)
            check(len(ids)==1 and (v,ph) not in inputs,'같은 환자의 서로 다른 영상을 선택하세요.')
            path=Path(d)/f'{j}.nii.gz';path.write_bytes(u.getvalue())
            x,r=load_frames(path)
            check((ph=='half_sequence' and len(x)>=4) or (ph!='half_sequence' and len(x)==1),'프레임 수와 파일명이 일치하지 않습니다.')
            inputs[v,ph]=x,r
    data={}
    for v in VIEWS:
        phases={k for a,k in inputs if a==v}
        if not phases:continue
        if phases=={'half_sequence'}:
            x,r=inputs[v,'half_sequence']
        elif phases=={'ED','ES'}:
            ed,r=inputs[v,'ED'];es,s=inputs[v,'ES']
            check(all(np.isclose(r[k],s[k]) for k in r),'ED·ES의 해상도 또는 간격이 다릅니다.')
            x=np.concatenate([ed,es])
        elif len(files)==1:
            x,r=next(iter(inputs.values()));r['phase']=next(iter(phases))
        else:raise ValueError('동일 단면 ED와 ES를 함께 올려주세요.')
        data[v]=x,r,{}
    check(len({len(x)>2 for x,r,g in data.values()})==1,'정지 영상과 시퀀스를 섞을 수 없습니다.')
    return data

def area(y,r):
    t,l,h,w=[int(r[k]) for k in ('pad_top','pad_left','resized_h','resized_w')]
    n=int((y[t:t+h,l:l+w]==1).sum())
    if r.get('no_scale'):return None
    return n*float(r['spacing_x'])*float(r['spacing_y'])*int(r['height'])*int(r['width'])/(h*w*100)

def dice(a,b):
    a=a==1;b=b==1
    return float(2*(a&b).sum()/(a.sum()+b.sum())) if a.any() or b.any() else None

def compute(data,net):
    stacks={};rows=[];log=[];series={};t=None;single={}
    for v,(x,r,gt) in data.items():
        m=infer(net,x)
        stacks[v]=(x,m,r)
        for i,ph in ([(0,r.get('phase','영상'))] if len(x)==1 else [(0,'ED'),(len(x)-1,'ES')]):
            rows.append({'단면':v,'시점':ph,'LV 면적 (cm²)':area(m[i],r),'LV Dice':dice(m[i],gt[i]) if i in gt else None})
        if len(x)>1:
            try:
                single[v]=[geometry(m[i],r,True) for i in [0,-1]]
            except ValueError as err: log.append(f'{v} · {err}')
    if len(single)==len(stacks) and single:
        a=list(single.values())
        series['endpoints']=np.array([volume(p,q) for p,q in zip(a[0],a[-1])])
        if series['endpoints'][0]<=series['endpoints'][1]:log.append('양 끝 프레임의 용적 역전')
    if len(stacks)==2 and all(len(z[0])>2 for z in stacks.values()):
        try:t,series=analyze(stacks,log)
        except (ValueError,cv2.error) as exc:log.append('시간 곡선 사용 불가 · '+str(exc))
    return dict(truth={v:z[2] for v,z in data.items()},stacks=stacks,rows=rows,log=list(dict.fromkeys(log)),series=series,t=t)

def overlay(x,m,alpha,show):
    img=np.repeat((x*255).round().astype('uint8')[:,:,None],3,axis=2)
    for label,color in enumerate(COLORS,1):
        if label>1 and not show:continue
        region=m==label
        img[region]=img[region]*(1-alpha)+np.array(color)*alpha
        cs,_=cv2.findContours(region.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img,cs,-1,color,1)
    return img

def report_data():
    file=OUT/'summary.json'
    if file.exists() and MODEL.exists():
        obj=json.loads(file.read_text(encoding='utf8'))
        if obj.get('model_sha256')==hashlib.sha256(MODEL.read_bytes()).hexdigest():
            return obj
    return None

def confirmed(files):
    """Require an exact byte match for every original file, not just an ID."""
    pid=None
    for u in files:
        m=re.fullmatch(r'(patient[0-9]+)_(2CH|4CH)_(ED|ES|half_sequence)\.nii\.gz',u.name)
        if not m or (pid and pid!=m[1]):return None
        pid=m[1]; p=RAW/pid/u.name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).digest()!=hashlib.sha256(u.getvalue()).digest():return None
    return pid

def attach_ground_truth(data,pid,patients):
    if pid not in patients or not (MASKS/'val_masks.npy').exists():return
    images=np.load(ROOT/'camus_preprocessed/val_images.npy',mmap_mode='r',allow_pickle=False)
    masks=np.load(MASKS/'val_masks.npy',mmap_mode='r',allow_pickle=False)
    for v,(x,r,gt) in data.items():
        for j,ph in ([(0,r['phase'])] if len(x)==1 else [(0,'ED'),(len(x)-1,'ES')]):
            i=int(patients[pid][v,ph]['index'])
            if np.allclose(x[j],images[i,0],atol=1e-5,rtol=0):gt[j]=masks[i]

def values(y,ref,offset=None):
    raw=ef(y)
    estimate=None if raw is None else raw-(offset or 0.)
    gap=estimate-ref if estimate is not None and ref is not None else None
    return estimate,gap,abs(gap) if gap is not None else None
