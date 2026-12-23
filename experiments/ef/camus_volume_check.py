"""CAMUS 검증용 EDV/ESV 분석. Python 표준 라이브러리만 사용. 원본 파일은 읽기 전용."""
from pathlib import Path
from statistics import mean
from collections import Counter
from math import isfinite, sqrt
import argparse, csv, re

BASE = Path(__file__).resolve().parents[2]

def num(s):
    try:
        x = float(str(s).replace(',', '.'))
        return x if isfinite(x) else None
    except ValueError:
        return None

def write(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

def read_cfg(path):
    if not path.is_file():
        return None
    data = {}
    for line in path.read_text(encoding='utf-8-sig', errors='replace').splitlines():
        m = re.match(r'^\s*([^:=]+)[:=]\s*([-+]?\d+(?:[.,]\d+)?)', line)
        if m:
            key = re.sub('[^a-z]', '', m[1].lower())
            data[key] = num(m[2])
    return tuple(data.get('lv'+k, data.get(k)) for k in ('edv','esv'))

def valid(v):
    return v is not None and all(x is not None and x>0 for x in v)

def choose(a,b):
    if valid(a) and valid(b):
        if any(abs(x-y)>0.010000001 for x,y in zip(a,b)):
            return None,'conflict'
        return a,'both'
    if valid(a): return a,'2CH_only'
    if valid(b): return b,'4CH_only'
    return None,'missing_or_invalid'

def ef(v):
    return 100*(1-v[1]/v[0])

def compare(row,tag,x,y):
    if not (valid(x) and valid(y)): return
    d,s=x
    D,S=y
    for name,i,j in [('edv',d,D),('esv',s,S)]:
        row[tag+'_'+name+'_ml']=i-j
        row[tag+'_'+name+'_rel_pct']=100*(i-j)/j
    # 두 교체 순서의 평균. 각 환자의 두 기여도 합은 EF(x)-EF(y)와 일치한다.
    row[tag+'_edv_effect_pp']=50*(s+S)*(1/D-1/d)
    row[tag+'_esv_effect_pp']=50*(S-s)*(1/d+1/D)
    row[tag+'_ef_volume_pp']=ef(x)-ef(y)

def analyze(src,raw):
    with src.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    ids=[r['patient_id'] for r in rows]
    if len(set(ids))!=50 or len(ids)!=50 or not all(re.fullmatch('patient[0-9]+',p) for p in ids):
        raise ValueError('검증 환자 ID 50명 확인 필요')
    result=[]
    for r in rows:
        pid=r['patient_id']
        a,b=[read_cfg(raw/pid/('Info_'+v+'.cfg')) for v in ('2CH','4CH')]
        ref,status=choose(a,b)
        recorded=num(r.get('reference_ef_pct'))
        x=dict(patient_id=pid,cfg_status=status,recorded_ef_pct=recorded,review=r.get('review',''))
        def pair(k):
            return tuple(num(r[k+'_'+t+'_ml']) for t in ('edv','esv'))
        pred,gt=pair('pred'),pair('gt')
        for k,v in [('pred',pred),('gt',gt),('cfg',ref),('cfg2',a),('cfg4',b)]:
            x[k+'_edv_ml'],x[k+'_esv_ml']=v or (None,None)
            if valid(v):
                x[k+'_ef_pct']=ef(v)
                if recorded is not None:
                    x[k+'_minus_recorded_pp']=ef(v)-recorded
        compare(x,'pred_cfg',pred,ref)
        compare(x,'gt_cfg',gt,ref)
        compare(x,'pred_gt',pred,gt)
        result.append(x)
    return result

def report(rows,out):
    out.mkdir(exist_ok=True,parents=True)
    write(out/'patients.csv',rows)
    print('CFG volumes:',dict(Counter(x['cfg_status'] for x in rows)))
    stats=[]
    def metric(k,label):
        v=[x[k] for x in rows if k in x]
        if not v: return
        m=dict(metric=k,n=len(v),bias=mean(v),mae=mean(map(abs,v)),rmse=sqrt(mean(z*z for z in v)))
        stats.append(m)
        print(f"  {label:22} n={len(v):2}  Bias {m['bias']:+8.3f}  MAE {m['mae']:7.3f}  RMSE {m['rmse']:7.3f}")
    print('EF vs recorded CAMUS EF (pp)')
    for k in ('pred','gt','cfg'):
        metric(k+'_minus_recorded_pp',k+' - recorded')
    for tag in ('pred_cfg','gt_cfg','pred_gt'):
        print(tag.replace('_',' - '))
        for phase in ('edv','esv'):
            metric(tag+'_'+phase+'_ml',phase.upper()+' (mL)')
            metric(tag+'_'+phase+'_rel_pct',phase.upper()+' relative (%)')
        metric(tag+'_ef_volume_pp','EF from volumes (pp)')
        pairs=[x for x in rows if tag+'_ef_volume_pp' in x]
        if pairs:
            d,s=[mean(x[tag+'_'+k+'_effect_pp'] for x in pairs) for k in ('edv','esv')]
            print(f'  EF bias breakdown (pp)   EDV {d:+.3f}   ESV {s:+.3f}   sum {d+s:+.3f}')
        else:
            print('  No valid volume pairs. See cfg_status in patients.csv.')
    if stats: write(out/'metrics.csv',stats)
    top=sorted((x for x in rows if 'pred_minus_recorded_pp' in x),key=lambda x:abs(x['pred_minus_recorded_pp']),reverse=True)
    if top:
        write(out/'ranked_errors.csv',top)
        print('Top 5 | predicted minus recorded EF (pp)')
        for x in top[:5]: print(f"  {x['patient_id']}  {x['pred_minus_recorded_pp']:+.2f}")
    print(out)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split',choices=['val'],default='val')
    parser.add_argument('--root',type=Path,default=BASE/'camus_400_50_50')
    parser.add_argument('--raw',type=Path,default=BASE/'data/CAMUS/database_nifti')
    args=parser.parse_args()
    base=args.root/'multiclass_lv_runs/aug2/unet/ef_biplane_center'/args.split
    try:
        src=base/'center/patients.csv'
        if not args.raw.is_dir(): print('CFG folder missing:',args.raw)
        report(analyze(src,args.raw),base/'volume_check')
    except (OSError,KeyError,ValueError) as err:
        raise SystemExit(f'분석 오류: {err}')
