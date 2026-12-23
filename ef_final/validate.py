"""Independent validation. Does not run test or change training outputs."""
import argparse, json, re, traceback, hashlib
import numpy as np
from network import load
from engine import ROOT,RAW,MODEL,OUT,matched,infer,seqpaths,analyze,ef
from measure import read,write,geometry,estimate,cfg_ref,check,VIEWS,PHASES

def splits():
    rr=read(ROOT/'multiclass4/baseline/manifest.csv')
    parts={}
    used=set()
    for part,n in [('train',400),('val',50),('test',50)]:
        g={}
        for i,r in enumerate(x for x in rr if x['split']==part):
            pid=r['patient_id']
            check(re.fullmatch('patient[0-9]+',pid) and int(r['index'])==i,'invalid patient/index')
            key=r['view'],r['phase']
            check(key not in g.setdefault(pid,{}),'duplicate')
            g[pid][key]=r
        check(len(g)==n and used.isdisjoint(g) and all(set(x)=={(v,p) for v in VIEWS for p in PHASES} for x in g.values()),'split mismatch')
        used.update(g)
        parts[part]=g
    return parts

def calibration(group):
    masks=np.load(ROOT/'multiclass4/baseline/train_masks.npy',mmap_mode='r',allow_pickle=False)
    check(masks.shape==(1600,256,256),'train mask shape')
    rows=[]; errors=[]
    for i,(pid,items) in enumerate(sorted(group.items()),1):
        rec={'patient_id':pid}
        try:
            ref,source=cfg_ref(RAW,pid)
            check(ref is not None,source)
            pred=estimate({k:geometry(masks[int(r['index'])],r,True) for k,r in items.items()})['ef_pct']
            errors.append(pred-ref)
            rec['gt_minus_cfg_pp']=pred-ref
        except Exception as exc: rec['error']=repr(exc)
        rows.append(rec)
        if i%100==0: print('Calibration',i,'/400',flush=True)
    write(OUT/'calibration_train.csv',rows)
    if len(errors)<360:
        print('Calibration skipped: fewer than 360 usable training patients')
        return None
    return float(np.median(errors))

def score(rows,key):
    err=np.array([r[key]-r['ref'] for r in rows if r.get(key)!=None and r.get('ref')!=None])
    n=len(err)
    if not n:return dict(method=key,n=0,goal='INCOMPLETE')
    mae=float(abs(err).mean())
    return dict(method=key,n=n,mae=mae,bias=float(err.mean()),rmse=float(np.sqrt((err**2).mean())),
                within5=int(sum(abs(err)<=5)),goal=('PASS' if mae<=5 else 'MISS') if n==50 else 'INCOMPLETE')

def main():
    args=argparse.ArgumentParser()
    args.add_argument('--split',choices=['val'],default='val')
    args.add_argument('--diagnose', nargs='+', metavar='ID', help='Inspect selected validation IDs only')
    args.add_argument('--no-calibration',action='store_true')
    a=args.parse_args()
    parts=splits()
    net=load(MODEL)
    print('Device',next(net.parameters()).device)
    folder=OUT/'diagnose' if a.diagnose else OUT
    folder.mkdir(parents=True,exist_ok=True)
    if not a.diagnose: (OUT/'summary.json').unlink(missing_ok=True)
    correction=None if a.diagnose or a.no_calibration else calibration(parts['train'])
    print('Training GT median offset (pp)',correction)
    keys=['endpoints','poly2','poly3','robust3']
    if correction is not None: keys+=['poly3_cal','robust3_cal']
    rows=[]; logs=[]
    group=parts['val']
    ids=[p for p in a.diagnose if p in group] if a.diagnose else sorted(group)
    check(ids,'No matching validation patients')
    inputs=np.load(ROOT/'camus_preprocessed/val_images.npy',mmap_mode='r',allow_pickle=False)
    for i,pid in enumerate(ids,1):
        r={'patient_id':pid}; log=[]
        try:
            ref,source=cfg_ref(RAW,pid)
            r.update(ref=ref,reference_source=source)
            if ref is None: log.append('reference: '+source)
            stacks={}
            for view,path in seqpaths(pid).items():
                targets=[inputs[int(group[pid][view,phase]['index']),0] for phase in PHASES]
                x,meta=matched(path,group[pid][view,'ED'],targets,log,view)
                m=infer(net,x)
                stacks[view]=x,m,meta
                r[view+'_frames']=len(x)
                for phase,idx in [('ED',0),('ES',-1)]:
                    saved=inputs[int(group[pid][view,phase]['index']),0]
                    r[view+'_'+phase+'_pixel_max']=float(np.max(abs(saved-x[idx])))
            t,curves=analyze(stacks,log)
            write(folder/(pid+'_curve.csv'),[dict(progress=float(t[j]),**{k:float(y[j]) for k,y in curves.items()}) for j in range(len(t))])
            for k,y in curves.items():
                r[k]=ef(y)
                r[k+'_edv']=float(y[0]);r[k+'_esv']=float(y[-1])
                if r[k] is None or r[k]<=0:log.append(k+' invalid or reversed')
            if correction is not None:
                for k in ['poly3','robust3']:
                    if r[k]!=None:
                        r[k+'_cal']=r[k]-correction
                        if not 0<r[k+'_cal']<100: log.append(k+'_cal out of range')
            r['status']='review' if log else 'ok'
        except Exception as e:
            r['status']='failed';r['exception']=repr(e)
            log.append(traceback.format_exc())
        r['notes']=' | '.join(log)
        logs.append(pid+'\n'+'\n'.join(log))
        rows.append(r)
        print(f"[{i}/{len(ids)}] {pid} {r['status']} poly3={r.get('poly3')} {r.get('exception','')}",flush=True)
    write(folder/'patients.csv',rows)
    (folder/'diagnostics.txt').write_text('\n\n'.join(logs),encoding='utf8')
    stats=[score(rows,k) for k in keys]
    common=[r for r in rows if all(r.get(k)!=None for k in keys) and r.get('ref')!=None]
    print('Goal MAE <= 5 pp requires 50/50. Negative EF retained for audit.')
    for s in stats:print(s)
    write(folder/'metrics.csv',stats)
    write(folder/'paired_metrics.csv',[score(common,k) for k in keys])
    summary=dict(metrics=stats,paired_n=len(common),offset=correction,
                 model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
                 split='val',review=sum(r['status']=='review' for r in rows),
                 failed=sum(r['status']=='failed' for r in rows))
    (folder/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(folder)

if __name__=='__main__': main()
