"""CAMUS ED → ES sequences. Predict without reference masks or recorded EF."""
import os
from pathlib import Path
import numpy as np
import cv2
import SimpleITK as sitk
from measure import geometry, volume, VIEWS, check
from network import infer

HOME=Path(__file__).resolve().parent
BASE=Path(os.environ.get('CAMUS_HOME',HOME.parent))
ROOT=BASE/'camus_400_50_50'
RAW=BASE/'data/CAMUS/database_nifti'
MODEL=ROOT/'multiclass_lv_runs/aug2/unet/model.pt'
OUT=MODEL.parent/'ef_v2/val'

def load_frames(path):
    reader=sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    size=reader.GetSize()
    check(len(size) in (2,3) and 0<np.prod(size,dtype=float)<=60_000_000 and
          max(size[:2])<=4096 and (len(size)==2 or size[2]<=160) and
          reader.GetNumberOfComponents()==1,'지원하지 않는 영상 크기 또는 채널')
    im=reader.Execute()
    a=sitk.GetArrayFromImage(im)
    if a.ndim==2: a=a[None]
    return prepare(a,im.GetSpacing()[:2])

def prepare(a,spacing):
    n,h,w=a.shape
    scale=256/max(h,w)
    H,W=max(1,round(h*scale)),max(1,round(w*scale))
    t,l=(256-H)//2,(256-W)//2
    r=dict(height=h,width=w,resized_h=H,resized_w=W,pad_top=t,pad_left=l,
           spacing_x=spacing[0],spacing_y=spacing[1])
    x=np.zeros((n,256,256),np.float32)
    for i,image in enumerate(a):
        b=cv2.resize(image.astype('float32'),(W,H),interpolation=cv2.INTER_LINEAR)
        b-=b.min()
        check(np.isfinite(b).all() and b.max()>0,f'frame {i+1}: invalid intensities')
        x[i,t:t+H,l:l+W]=b/max(b.max(),1e-8)
    return x,r

def stack(net,path):
    x,r=load_frames(path)
    return x,infer(net,x),r

def sample(mask,r,view,log):
    n=len(mask)
    check(n>=4,f'{view} needs at least 4 frames')
    ok={}
    for i,y in enumerate(mask):
        try:
            g=geometry(y,r,True)
            ok[i]=np.r_[g['length'],g['width']]
            if g['flags']: log.append(f"{view} #{i+1} flags {','.join(g['flags'])}")
        except (ValueError,cv2.error,AssertionError) as exc:
            log.append(f'{view} #{i+1} {exc!r}')
    # Do not extrapolate missing endpoints or bridge long/sparse failures.
    check(0 in ok and n-1 in ok,f'{view}: missing endpoint')
    idx=np.array(list(ok))
    check(len(ok)>=max(4,.8*n) and np.diff(idx).max()<=3,f'{view}: insufficient geometry')
    return idx/(n-1),np.array(list(ok.values())),n

def align(series):
    t=np.linspace(0,1,max(x[2] for x in series))
    mats=[np.stack([np.interp(t,idx,col) for col in values.T],axis=1) for idx,values,_ in series]
    a,b=mats
    y=np.pi/4*np.mean(a[:,1:]*b[:,1:],axis=1)*np.maximum(a[:,0],b[:,0])/1000
    check(np.isfinite(y).all() and min(y)>0,'invalid volume curve')
    return t,y

def curves(t,y):
    result={'endpoints':y}
    for degree in (2,3):
        X=np.vander(t*2-1,degree+1)
        def fit(w):
            return X@np.linalg.lstsq(X*w[:,None],y*w,rcond=None)[0]
        pred=fit(np.ones(len(y)))
        result['poly'+str(degree)]=pred
        if degree==3:
            # Huber IRLS reduces influence of isolated unstable frames.
            for _ in range(6):
                residual=y-pred
                scale=max(1e-6,1.4826*np.median(abs(residual-np.median(residual))))
                pred=fit(np.sqrt(np.minimum(1,1.345*scale/np.maximum(abs(residual),1e-8))))
            result['robust3']=pred
    return result

def ef(y):
    d,s=y[0],y[-1]
    if not (np.isfinite(y).all() and min(y)>0): return None
    return float(100*(1-s/d))  # keep signed result in research metrics

def analyze(stacks,log):
    series=[sample(stacks[v][1],stacks[v][2],v,log) for v in VIEWS]
    t,y=align(series)
    if y[-1]>=y[0]: log.append('EDV <= ESV at endpoints')
    return t,curves(t,y)

def seqpaths(pid):
    return {v:RAW/pid/f'{pid}_{v}_half_sequence.nii.gz' for v in VIEWS}

def matched(path,meta,targets,log,v):
    """Match actual images, never the reference EF, when CFG indexing differs."""
    x,r=load_frames(path)
    cfg={}
    for line in (path.parent/f'Info_{v}.cfg').read_text(encoding='utf-8-sig').splitlines():
        key,_,val=line.partition(':')
        cfg[key.strip()]=val.strip()
    n=len(x)
    try:
        a,b=int(cfg['ED'])-1,int(cfg['ES'])-1
        if not 0<=a<b<n: log.append(f'{v}: cfg ED/ES {a+1},{b+1} vs {n} frames')
        if n!=int(cfg['NbFrame']):log.append(f"{v}: NbFrame={cfg['NbFrame']} actual={n}")
    except (KeyError,ValueError):
        log.append(v+': incomplete ED/ES/NbFrame');a,b=-1,-1
    if any(int(meta[k])!=r[k] for k in ('height','width')):log.append(v+': spatial size mismatch')
    if not np.allclose([float(meta[k]) for k in ('spacing_x','spacing_y')],[r['spacing_x'],r['spacing_y']]):
        log.append(v+': spacing mismatch; using sequence spacing')
    distances=[np.max(abs(x-z),axis=(1,2)) for z in targets]
    if not (0<=a<b<n and distances[0][a]<=1e-5 and distances[1][b]<=1e-5):
        matches=[np.flatnonzero(d<=1e-5) for d in distances]
        if distances[0][0]<=1e-5 and distances[1][-1]<=1e-5:
            a,b=0,n-1
        elif all(len(m)==1 for m in matches):
            a,b=(int(m[0]) for m in matches)
        else:
            raise ValueError(f'{v}: ambiguous/missing ED ES matches {matches}; min errors {[float(d.min()) for d in distances]}')
        log.append(f'{v}: ED/ES matched by pixels {a+1},{b+1}')
    check(abs(b-a)>=3,v+' insufficient ED-ES interval')
    return x[np.arange(a,b+(1 if b>a else -1),1 if b>a else -1)],r
