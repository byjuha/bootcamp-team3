"""Locked comparison of CAMUS V2 robust3 vs robust3_cal. Never fits on test."""
from pathlib import Path
import os,hashlib,traceback,json,csv,re
from datetime import datetime
import numpy as np
if not os.environ.get("CAMUS_HOME"):
    for parent in Path(__file__).resolve().parents:
        if (parent/'camus_400_50_50').is_dir():
            os.environ['CAMUS_HOME']=str(parent)
            break
from engine import MODEL,ROOT,OUT,RAW,matched,seqpaths,analyze,ef,infer
from network import load
from measure import check,read,write,cfg_ref,VIEWS,PHASES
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

def frozen(parts):
    meta=json.loads((OUT/'summary.json').read_text(encoding='utf8'))
    check(meta.get('split')=='val' and meta.get('offset') is not None,'V2 validation offset missing')
    digest=hashlib.sha256(MODEL.read_bytes()).hexdigest()
    check(digest==meta['model_sha256'],'model.pt differs from V2 validation')
    offset=float(meta['offset'])
    check(np.isfinite(offset),'offset not finite')
    cal=read(OUT/'calibration_train.csv')
    check(len(cal)==400 and {x['patient_id'] for x in cal}==set(parts['train']),'calibration IDs differ from train')
    errors=[float(x['gt_minus_cfg_pp']) for x in cal if x.get('gt_minus_cfg_pp')]
    check(len(errors)>=360 and np.isclose(np.median(errors),offset,rtol=0,atol=1e-8),'offset differs from training median')
    val=read(OUT/'patients.csv')
    check(len(val)==50 and {x['patient_id'] for x in val}==set(parts['val']),'validation IDs differ')
    return offset,digest,len(errors)

def summarize(rows):
    valid=[r for r in rows if r['status']!='failed']
    n=len(valid)
    if not n:return {'paired_n':0,'goal':'INCOMPLETE','metrics':[]}
    e=np.array([[r[k]-r['ref'] for k in ('robust3','robust3_cal')] for r in valid])
    diff=abs(e[:,1])-abs(e[:,0])
    rng=np.random.default_rng(42)
    boot=diff[rng.integers(0,n,size=(10000,n))].mean(axis=1)
    metrics=[]
    for k,v in zip(['robust3','robust3_cal'],e.T):
        metrics.append(dict(method=k,n=n,mae_pp=float(abs(v).mean()),bias_pp=float(v.mean()),
                            rmse_pp=float(np.sqrt((v*v).mean())),within5=int(sum(abs(v)<=5)),
                            out_of_range=int(sum(not 0<r[k]<100 for r in valid))))
    return dict(paired_n=n,metrics=metrics,delta_mae_pp=float(diff.mean()),
                paired_bootstrap95_pp=np.percentile(boot,[2.5,97.5]).tolist() if n>=2 else None,
                improved=int(sum(diff < -1e-8)),unchanged=int(sum(abs(diff)<=1e-8)),worse=int(sum(diff>1e-8)),
                goal=('PASS' if metrics[1]['mae_pp']<=5 else 'MISS') if n==50 else 'INCOMPLETE')

def main():
    parts=splits()
    offset,digest,usable=frozen(parts)
    group=parts['test']
    inputs=np.load(ROOT/'camus_preprocessed/test_images.npy',mmap_mode='r',allow_pickle=False)
    check(inputs.shape==(200,1,256,256),'expected test_images shape (200,1,256,256)')
    net=load(MODEL)
    print(f'Test 50 | train/val/test overlap 0 | {next(net.parameters()).device} | offset {offset:+.6f} pp')
    folder=OUT.parent/'test'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True,exist_ok=False)
    rows=[];trace=[]
    for i,(pid,items) in enumerate(sorted(group.items()),1):
        row=dict(patient_id=pid,status='failed');log=[]
        try:
            stacks={}
            for v,path in seqpaths(pid).items():
                targets=[inputs[int(items[v,ph]['index']),0] for ph in PHASES]
                x,r=matched(path,items[v,'ED'],targets,log,v)
                stacks[v]=(x,infer(net,x),r)
            _,curves=analyze(stacks,log)
            pre=ef(curves['robust3'])
            check(pre is not None and np.isfinite(pre),'invalid robust3 volumes')
            post=pre-offset
            row.update(robust3=pre,robust3_cal=post)
            if not (0<pre<100 and 0<post<100):log.append('out_of_range')
            ref,source=cfg_ref(RAW,pid)
            check(ref is not None and np.isfinite(ref),f'CAMUS reference {source}')
            row.update(ref=ref,reference_source=source,before_abs_pp=abs(pre-ref),after_abs_pp=abs(post-ref),
                       delta_abs_pp=abs(post-ref)-abs(pre-ref),status='review' if log else 'ok')
        except Exception as exc:
            row['error']=repr(exc)
            trace.append(pid+'\n'+traceback.format_exc())
        row['notes']=' | '.join(log)
        rows.append(row)
        print(f"[{i:02d}/50] {pid} {row['status']} {row.get('error','')}",flush=True)
    write(folder/'patients.csv',rows)
    (folder/'errors.txt').write_text('\n'.join(trace),encoding='utf8')
    result=summarize(rows)
    result.update(split='test',model_sha256=digest,offset_pp=offset,train_calibration_n=usable,
                  failed=50-result['paired_n'],review=sum(r['status']=='review' for r in rows))
    (folder/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print(f"\nTEST | paired {result['paired_n']}/50 | failed {result['failed']} | review {result['review']}")
    if result['metrics']:
        write(folder/'metrics.csv',result['metrics'])
        for r in result['metrics']:
            print("{method:12} MAE {mae_pp:.5f} | Bias {bias_pp:+.5f} | RMSE {rmse_pp:.5f} | within5 {within5}/{n} | out_of_range {out_of_range}".format(**r))
        print("Delta MAE (after - before) {delta_mae_pp:+.5f} pp".format(**result))
        if result['paired_bootstrap95_pp']:
            print("Paired bootstrap 95% CI [{:+.5f}, {:+.5f}] pp".format(*result['paired_bootstrap95_pp']))
        print('Improved {improved} | unchanged {unchanged} | worse {worse}'.format(**result))
    print('After MAE <= 5 pp:',result['goal'])
    print(folder)
    if result['failed']:print('Incomplete cohort. Inspect errors.txt before interpreting results.')

if __name__=='__main__':
    try:main()
    except (OSError,ValueError,KeyError) as e:raise SystemExit(f'실행 오류: {e}')
