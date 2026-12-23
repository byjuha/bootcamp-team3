"""CAMUS 4클래스 U-Net 및 Attention U-Net. 검증 LV Dice 기준으로 조기 종료 및 최적 가중치 저장.
python train_multiclass4_lv.py                    # Baseline 두 모델
python train_multiclass4_lv.py --dataset all      # 4개 데이터셋 × 두 모델
python train_multiclass4_lv.py --test --model unet --dataset baseline
"""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import cv2
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
import torch
from torch import nn
from torch.nn import functional as F


def double_conv(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """4단계 인코더와 디코더. 출력은 softmax 적용 전의 4채널 logit이다."""

    def __init__(self, base=32):
        super().__init__()
        channels = [base * 2**i for i in range(5)]
        self.enc = nn.ModuleList()
        prev = 1
        for c in channels[:-1]:
            self.enc.append(double_conv(prev, c))
            prev = c
        self.pool = nn.MaxPool2d(2)
        self.bridge = double_conv(channels[-2], channels[-1])
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for c in reversed(channels[:-1]):
            self.up.append(nn.ConvTranspose2d(2*c, c, kernel_size=2, stride=2))
            self.dec.append(double_conv(2*c, c))
        self.out = nn.Conv2d(base, 4, kernel_size=1)

    def forward(self, x):
        skips = []
        for encoder in self.enc:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bridge(x)
        for up, decoder, skip in zip(self.up, self.dec, reversed(skips)):
            x = decoder(torch.cat((up(x), skip), dim=1))
        return self.out(x)


class AttentionGate(nn.Module):
    """같은 해상도의 인코더 특징과 업샘플링 결과로 위치별 가중치를 계산한다."""
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 1)
        def project():
            return nn.Sequential(nn.Conv2d(channels, hidden, 1, bias=False),
                                 nn.BatchNorm2d(hidden))
        self.skip_proj = project()
        self.gate_proj = project()
        self.alpha = nn.Sequential(nn.ReLU(), nn.Conv2d(hidden, 1, 1), nn.Sigmoid())

    def forward(self, skip, gate):
        weights = self.alpha(self.skip_proj(skip) + self.gate_proj(gate))
        return skip * weights


class AttentionUNet(UNet):
    """기존 4단계 U-Net의 각 스킵 연결에 additive spatial attention을 적용한 변형."""
    def __init__(self, base=32):
        super().__init__(base=base)
        self.gates = nn.ModuleList(AttentionGate(layer.out_channels) for layer in self.up)

    def forward(self, x):
        skips = []
        for encoder in self.enc:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bridge(x)
        for up, gate, decoder, skip in zip(self.up, self.gates, self.dec, reversed(skips)):
            x = up(x)
            x = decoder(torch.cat((x, gate(skip, x)), dim=1))
        return self.out(x)


MODELS = {'unet': UNet, 'attention': AttentionUNet}
FOLDERS = {'baseline':'camus_preprocessed', 'aug1':'camus_aug1',
           'aug2':'camus_aug2_balanced', 'aug3':'camus_aug3_balanced_sigma05'}
N = {'train':1600, 'val':200, 'test':200}
LABELS = ('lv','myocardium','la')
GROUPS = ('2CH_ED','2CH_ES','4CH_ED','4CH_ES')
ROOT = Path(__file__).resolve().parent / 'camus_400_50_50'
SEED, EPOCHS, PATIENCE, BATCH = 42, 30, 5, 8
LR, MIN_LR = 3e-4, 1e-5


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    temp=path.with_suffix('.csv.tmp')
    with temp.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def save(path, obj):
    tmp=path.with_suffix('.pt.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)


def seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True


def read_manifest(root,stage):
    folder=root/'multiclass4'
    check((folder/'complete.json').is_file(),'multiclass4/complete.json 없음. prepare_multiclass4.py 완료 여부를 확인하세요.')
    rows=csv_rows(folder/stage/'manifest.csv')
    base=csv_rows(root/FOLDERS['baseline']/'manifest.csv')
    train=csv_rows(root/FOLDERS[stage]/'manifest.csv') if stage!='baseline' else base
    check(len(rows)==sum(N.values()),'manifest 행 수 오류')
    parts={}
    people=set()
    for part,n in N.items():
        rr=[r for r in rows if r['split']==part]
        ref=[r for r in (train if part=='train' else base) if r['split']==part]
        keys=('patient_id','view','phase','index')
        check(len(rr)==len(ref)==n and all(int(r['index'])==i and
               all(r[k]==ref[i][k] for k in keys) for i,r in enumerate(rr)),part+' 영상/마스크 순서 불일치')
        ids={r['patient_id'] for r in rr}
        check(len(ids)*4==n and people.isdisjoint(ids) and
              {(r['patient_id'],r['view']+'_'+r['phase']) for r in rr}==
              {(pid,g) for pid in ids for g in GROUPS},part+' 환자 중복 또는 단면 오류')
        people.update(ids)
        parts[part]=rr
    return parts


def data(root,stage,part):
    # 증강된 훈련 영상과 각 단계의 새 마스크를 짝짓고 검증/테스트 영상은 공유한다.
    image_folder=root/FOLDERS[stage if part=='train' else 'baseline']
    x=np.load(image_folder/f'{part}_images.npy',allow_pickle=False)
    y=np.load(root/'multiclass4'/stage/f'{part}_masks.npy',allow_pickle=False)
    n=N[part]
    check(x.shape==(n,1,256,256) and x.dtype==np.float32 and 0<=x.min()<=x.max()<=1,'입력 영상 오류')
    check(y.shape==(n,256,256) and y.dtype==np.uint8 and y.max()==3 and
          all((y==i).any() for i in range(4)), '4클래스 정답 오류')
    old=np.load(image_folder/f'{part}_masks.npy',mmap_mode='r',allow_pickle=False)
    check(np.array_equal(y==1,old),part+' 기존 LV와 픽셀 불일치')
    if part!='train' and stage!='baseline':
        shared=np.load(root/'multiclass4'/'baseline'/f'{part}_masks.npy',mmap_mode='r',allow_pickle=False)
        check(np.array_equal(y,shared),part+' 공통 정답 불일치')
    h=hashlib.sha256()
    for a in (x,y):
        h.update(memoryview(np.ascontiguousarray(a)))
    return TensorDataset(torch.from_numpy(x),torch.from_numpy(y)),h.hexdigest()


def loss_fn(logits,y):
    # CE에는 배경 포함, Soft Dice에는 3개 구조만 포함. 모든 연산은 float32.
    z=logits.float()
    p=z.softmax(dim=1)[:,1:]
    target=F.one_hot(y,4).movedim(-1,1)[:,1:].float()
    inter=(p*target).sum((2,3))
    total=p.sum((2,3))+target.sum((2,3))
    soft=(2*inter+1e-6)/(total+1e-6)
    return 0.5*F.cross_entropy(z,y)+0.5*(1-soft.mean())


def hard_dice(pred,y):
    # [B,3]. 정답과 예측이 모두 없는 클래스는 평균에서 제외한다.
    ids=torch.arange(1,4,device=y.device)[None,:,None,None]
    a,b=pred[:,None]==ids,y[:,None]==ids
    n=a.sum((2,3))+b.sum((2,3))
    return (2.*(a & b).sum((2,3))/n.clamp_min(1)).masked_fill(n==0,float('nan'))


def scores(d):
    means=np.nanmean(d,axis=0)
    check(np.isfinite(means).all(),'평가 가능한 구조별 정답이 부족합니다.')
    return dict(mean_dice=float(means.mean()),**dict(zip(LABELS,means.tolist())))


@torch.inference_mode()
def evaluate(net,ds,device):
    net.eval()
    values=[]; predictions=[]; total=0.
    for x,y in DataLoader(ds,batch_size=BATCH,shuffle=False):
        y=y.to(device,dtype=torch.long)
        z=net(x.to(device))
        total+=loss_fn(z,y).item()*len(y)
        pred=z.argmax(1)
        values.append(hard_dice(pred,y).cpu().numpy())
        predictions.append(pred.byte().cpu().numpy())
    check(np.isfinite(total),'평가 손실이 유한하지 않습니다.')
    d=np.concatenate(values).astype(float)
    return dict(**scores(d),loss=total/len(ds)),d,np.concatenate(predictions)


def fit(net,ds,val,device,out):
    amp=device.type=='cuda'
    opt=torch.optim.Adam(net.parameters(),lr=LR)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS,eta_min=MIN_LR)
    scaler=torch.amp.GradScaler('cuda',enabled=amp)
    history=[]; best=-1.; epoch_best=0; weights=None
    last=out/'last.pt'
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=True)
        net.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        sch.load_state_dict(ck['scheduler'])
        scaler.load_state_dict(ck['scaler'])
        history,weights=ck['history'],ck['best_weights']
        best,epoch_best=history[-1]['best_lv_dice'],history[-1]['best_epoch']
        del ck
        print('이전 학습 복원',len(history),flush=True)
    for epoch in range(len(history)+1,EPOCHS+1):
        if len(history)-epoch_best>=PATIENCE:
            break
        net.train()
        loss_sum=0.; train_d=[]
        loader=DataLoader(ds,batch_size=BATCH,shuffle=True,pin_memory=amp,
                          generator=torch.Generator().manual_seed(SEED+epoch-1))
        lr=opt.param_groups[0]['lr']
        for x,y in loader:
            x=x.to(device,non_blocking=True)
            y=y.to(device,dtype=torch.long,non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type,enabled=amp):
                z=net(x)
            loss=loss_fn(z,y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum=loss_sum+loss.detach()*len(y)
            train_d.append(hard_dice(z.detach().argmax(1),y))
        train_loss=float(loss_sum/len(ds))
        check(np.isfinite(train_loss),'훈련 손실 오류')
        train_score=scores(torch.cat(train_d).cpu().numpy().astype(float))['mean_dice']
        stats,_,_=evaluate(net,val,device)
        sch.step()
        if stats['lv']>best:
            best=stats['lv']
            epoch_best=epoch
            weights={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        history.append(dict(epoch=epoch,lr=lr,train_loss=train_loss,train_dice=train_score,
                       **{'val_'+k:v for k,v in stats.items()},best_epoch=epoch_best,best_lv_dice=best))
        save(last,dict(model=net.state_dict(),optimizer=opt.state_dict(),scheduler=sch.state_dict(),
                       scaler=scaler.state_dict(),history=history,best_weights=weights))
        write_csv(out/'history.csv',history)
        print(f"{epoch:02}/{EPOCHS} | Train mean {train_score:.5f} | Val mean {stats['mean_dice']:.5f} | "
              f"LV {stats['lv']:.5f} MYO {stats['myocardium']:.5f} LA {stats['la']:.5f} | "
              f"best LV {best:.6f} @ {epoch_best} | wait {epoch-epoch_best}/{PATIENCE}",flush=True)
    write_csv(out/'history.csv',history)
    save(out/'model.pt',weights)


def load_model(path,model,device='cpu'):
    net=MODELS[model]()
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return net.to(device).eval()


def report(out,part,ds,rows,net,device):
    stats,d,preds=evaluate(net,ds,device)
    history=csv_rows(out/'history.csv')
    best=history[-1]
    if part=='val':
        check(abs(float(best['best_lv_dice'])-stats['lv'])<1e-5,'저장된 모델 검증 점수가 다릅니다.')
    group=np.array([r['view']+'_'+r['phase'] for r in rows])
    write_csv(out/f'{part}_groups.csv',[dict(group=g,**scores(d[group==g])) for g in GROUPS])
    write_csv(out/f'{part}_frames.csv',[dict(index=i,patient_id=r['patient_id'],group=group[i],
              **dict(zip(LABELS,d[i].tolist()))) for i,r in enumerate(rows)])
    np.save(out/f'{part}_pred.npy',preds,allow_pickle=False)
    # 단면별 평균 Dice가 가장 낮은 예시. 열 순서: 입력, 정답, 예측.
    colors=np.array([[0,0,0],[170,222,48],[60,166,255],[255,137,149]],np.uint8)
    panels=[]
    for g in GROUPS:
        ix=np.flatnonzero(group==g)
        i=ix[np.nanargmin(np.nanmean(d[ix],axis=1))]
        x=ds.tensors[0][i,0].numpy()
        gray=cv2.cvtColor((x*255).round().astype('uint8'),cv2.COLOR_GRAY2BGR)
        cols=[gray]
        for mask in (ds.tensors[1][i].numpy(),preds[i]):
            pic=gray.copy()
            fg=mask>0
            pic[fg]=cv2.addWeighted(gray,.48,colors[mask],.52,0)[fg]
            cols.append(pic)
        band=np.full((36,768,3),24,np.uint8)
        for j,txt in enumerate([f"{g}  #{i}",'Ground truth','Prediction']):
            cv2.putText(band,txt,(j*256+8,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(238,238,238),1,cv2.LINE_AA)
        panels.extend([band,np.hstack(cols)])
    check(cv2.imwrite(str(out/f'{part}_lowest.png'),np.vstack(panels)),'PNG 저장 실패')
    return dict(best_epoch=int(best['best_epoch']),epochs_run=len(history),**stats)

def experiment(root,stage,models,device,test):
    parts=read_manifest(root,stage)
    print(f'{stage} | Train 400 / Val 50 / Test 50 | Patient overlap 0',flush=True)
    val,vhash=data(root,stage,'val')
    if test:
        ds,thash=data(root,stage,'test')
    else:
        train,trhash=data(root,stage,'train')
    parent=root/'multiclass_lv_runs'
    for model in models:
        seed()
        out=parent/stage/model
        config=dict(monitor='val_lv',model=model,dataset=stage,seed=SEED,batch=BATCH,epochs=EPOCHS,patience=PATIENCE,
                    lr=LR,min_lr=MIN_LR,optimizer='Adam',scheduler='CosineAnnealingLR',weight_decay=0,
                    loss='0.5 CE + 0.5 foreground soft Dice',classes=['background',*LABELS],
                    val_hash=vhash,manifest_hash=hashlib.sha256((root/'multiclass4'/stage/'manifest.csv').read_bytes()).hexdigest())
        cfg=out/'config.json'
        print(f'\n{model} | {stage}',flush=True)
        if test:
            check(cfg.is_file() and (out/'model.pt').is_file(),'해당 모델의 학습을 먼저 완료하세요.')
            old=json.loads(cfg.read_text())
            check(all(old.get(k)==v for k,v in config.items()),'학습 당시의 설정, 검증 자료 또는 명단과 다릅니다.')
            part='test'
        else:
            config.update(train_hash=trhash,amp=device.type=='cuda',torch_version=str(torch.__version__))
            if cfg.exists():
                check(json.loads(cfg.read_text())==config,'기존 실행 설정과 다릅니다. 기존 폴더를 보존합니다.')
            else:
                check(not out.exists() or not any(out.iterdir()),'설정 없는 기존 폴더가 있습니다.')
                out.mkdir(parents=True,exist_ok=True)
                cfg.write_text(json.dumps(config,indent=2))
            if not (out/'model.pt').exists():
                net=MODELS[model]().to(device)
                print('Parameters',sum(p.numel() for p in net.parameters()),flush=True)
                fit(net,train,val,device,out)
                del net
            else:
                print('완료된 모델 재사용')
            part='val'
            ds=val
        net=load_model(out/'model.pt',model,device)
        summary=report(out,part,ds,parts[part],net,device)
        del net
        row=dict(dataset=stage,model=model,monitor='val_lv',**summary)
        if test:
            row.update(test_hash=thash)
        write_csv(out/f'{part}_summary.csv',[row])
        print(f"{part} | epoch {row['best_epoch']} | LV {row['lv']:.6f} | MYO {row['myocardium']:.6f} | "
              f"LA {row['la']:.6f} | Mean Dice {row['mean_dice']:.6f}",flush=True)
        if not test:
            prev=root/'multiclass_runs'/stage/model
            if (prev/'val_summary.csv').is_file() and (prev/'config.json').is_file():
                old_cfg=json.loads((prev/'config.json').read_text())
                if old_cfg=={k:v for k,v in config.items() if k!='monitor'}:
                    prior=csv_rows(prev/'val_summary.csv')[0]
                    comparison=[]
                    for key in ('lv','myocardium','la','mean_dice'):
                        a,b=float(prior[key]),row[key]
                        comparison.append(dict(metric=key,mean_epoch=prior['best_epoch'],lv_epoch=row['best_epoch'],
                            mean_selected=a,lv_selected=b,delta_pp=100*(b-a)))
                        print(f"{key:12} | {a:.6f} -> {b:.6f} | {100*(b-a):+.4f}%p")
                    write_csv(out/'selection_comparison.csv',comparison)
                else:
                    print('기존 실행과 설정 또는 데이터가 달라 자동 비교를 생략합니다.')
        # 완료한 조합을 한 표로 갱신한다.
        results=[]
        for s in FOLDERS:
            for kind in MODELS:
                f=parent/s/kind/f'{part}_summary.csv'
                if f.is_file():
                    results.extend(csv_rows(f))
        write_csv(parent/('test.csv' if test else 'validation.csv'),results)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT,help='camus_400_50_50 폴더 경로')
    parser.add_argument('--dataset',choices=[*FOLDERS,'all'],default='baseline')
    parser.add_argument('--model',choices=[*MODELS,'both'],default='both')
    parser.add_argument('--cpu',action='store_true')
    parser.add_argument('--test',action='store_true',help='선택한 한 모델만 테스트')
    args=parser.parse_args()
    if args.test and (args.model=='both' or args.dataset=='all'):
        parser.error('--test 실행 시 --model unet 또는 attention 및 단일 데이터셋을 선택하세요.')
    device=torch.device('cpu' if args.cpu else 'cuda')
    check(args.cpu or torch.cuda.is_available(),'CUDA를 확인하거나 --cpu 옵션을 사용하세요.')
    print('Device:',torch.cuda.get_device_name(0) if not args.cpu else 'CPU')
    for stage in (FOLDERS if args.dataset=='all' else [args.dataset]):
        experiment(args.root,stage,list(MODELS) if args.model=='both' else [args.model],device,args.test)
    print('결과:',args.root/'multiclass_lv_runs'/('test.csv' if args.test else 'validation.csv'))


if __name__=='__main__':
    try:
        main()
    except torch.cuda.OutOfMemoryError:
        raise SystemExit('GPU 메모리가 부족합니다. 다른 GPU 작업을 닫고 같은 명령으로 재개하세요.')
    except (ValueError,OSError,KeyError) as exc:
        raise SystemExit(f'실행 오류: {exc}')
