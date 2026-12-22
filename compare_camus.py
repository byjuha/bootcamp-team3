"""로컬 전용 CAMUS 비교. byjuha/bootcamp-team3 @ ff9da80
모델 정의 출처: early400/unet.py, early400/train_trial5.py, attention_unet/models/attention_unet.py
python compare_camus.py [--team team_model.pt] [--split val|test]
"""
import argparse, base64, csv, json
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn

def double_conv(in_ch, out_ch):
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True), nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))

class UNet(nn.Module):
    """4단계 인코더와 디코더. 출력은 sigmoid 적용 전의 logit이다."""

    def __init__(self, base=32):
        super().__init__()
        channels = [base * 2 ** i for i in range(5)]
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
            self.up.append(nn.ConvTranspose2d(2 * c, c, kernel_size=2, stride=2))
            self.dec.append(double_conv(2 * c, c))
        self.out = nn.Conv2d(base, 1, kernel_size=1)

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

class OwnGate(nn.Module):
    """같은 해상도의 인코더 특징과 업샘플링 결과로 위치별 가중치를 계산한다."""

    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 1)

        def project():
            return nn.Sequential(nn.Conv2d(channels, hidden, 1, bias=False), nn.BatchNorm2d(hidden))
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
        self.gates = nn.ModuleList((OwnGate(layer.out_channels) for layer in self.up))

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

class AttentionGate(nn.Module):

    def __init__(self, F_g, F_l, F_int):
        super(AttentionGate, self).__init__()
        self.W_g = nn.Sequential(nn.Conv2d(F_g, F_int, kernel_size=1), nn.BatchNorm2d(F_int))
        self.W_x = nn.Sequential(nn.Conv2d(F_l, F_int, kernel_size=1), nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, kernel_size=1), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        combined = self.relu(g1 + x1)
        attention = self.psi(combined)
        output = x * attention
        return output

class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()
        self.conv = nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True), nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.conv(x)

class Encoder(nn.Module):

    def __init__(self, in_channels=1):
        super(Encoder, self).__init__()
        self.enc1 = ConvBlock(in_channels, 32)
        self.enc2 = ConvBlock(32, 64)
        self.enc3 = ConvBlock(64, 128)
        self.enc4 = ConvBlock(128, 256)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        e1 = self.enc1(x)
        p1 = self.pool(e1)
        e2 = self.enc2(p1)
        p2 = self.pool(e2)
        e3 = self.enc3(p2)
        p3 = self.pool(e3)
        e4 = self.enc4(p3)
        p4 = self.pool(e4)
        return (e1, e2, e3, e4, p4)

class Bottleneck(nn.Module):

    def __init__(self):
        super(Bottleneck, self).__init__()
        self.conv = ConvBlock(256, 512)

    def forward(self, x):
        return self.conv(x)

class Decoder(nn.Module):

    def __init__(self):
        super(Decoder, self).__init__()
        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.att4 = AttentionGate(256, 256, 128)
        self.conv4 = ConvBlock(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.att3 = AttentionGate(128, 128, 64)
        self.conv3 = ConvBlock(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.att2 = AttentionGate(64, 64, 32)
        self.conv2 = ConvBlock(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.att1 = AttentionGate(32, 32, 16)
        self.conv1 = ConvBlock(64, 32)

    def forward(self, bottleneck, e1, e2, e3, e4):
        d4 = self.up4(bottleneck)
        x4 = self.att4(d4, e4)
        d4 = torch.cat([d4, x4], dim=1)
        d4 = self.conv4(d4)
        d3 = self.up3(d4)
        x3 = self.att3(d3, e3)
        d3 = torch.cat([d3, x3], dim=1)
        d3 = self.conv3(d3)
        d2 = self.up2(d3)
        x2 = self.att2(d2, e2)
        d2 = torch.cat([d2, x2], dim=1)
        d2 = self.conv2(d2)
        d1 = self.up1(d2)
        x1 = self.att1(d1, e1)
        d1 = torch.cat([d1, x1], dim=1)
        d1 = self.conv1(d1)
        return d1

class Decoder(nn.Module):

    def __init__(self):
        super(Decoder, self).__init__()
        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.att4 = AttentionGate(256, 256, 128)
        self.conv4 = ConvBlock(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.att3 = AttentionGate(128, 128, 64)
        self.conv3 = ConvBlock(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.att2 = AttentionGate(64, 64, 32)
        self.conv2 = ConvBlock(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.att1 = AttentionGate(32, 32, 16)
        self.conv1 = ConvBlock(64, 32)

    def forward(self, bottleneck, e1, e2, e3, e4):
        d4 = self.up4(bottleneck)
        x4 = self.att4(d4, e4)
        d4 = torch.cat([d4, x4], dim=1)
        d4 = self.conv4(d4)
        d3 = self.up3(d4)
        x3 = self.att3(d3, e3)
        d3 = torch.cat([d3, x3], dim=1)
        d3 = self.conv3(d3)
        d2 = self.up2(d3)
        x2 = self.att2(d2, e2)
        d2 = torch.cat([d2, x2], dim=1)
        d2 = self.conv2(d2)
        d1 = self.up1(d2)
        x1 = self.att1(d1, e1)
        d1 = torch.cat([d1, x1], dim=1)
        d1 = self.conv1(d1)
        return d1

class TeamAttention(nn.Module):

    def __init__(self, in_channels=1, out_channels=1):
        super(TeamAttention, self).__init__()
        self.encoder = Encoder(in_channels)
        self.bottleneck = Bottleneck()
        self.decoder = Decoder()
        self.out_conv = nn.Conv2d(in_channels=32, out_channels=out_channels, kernel_size=1)

    def forward(self, x):
        e1, e2, e3, e4, p4 = self.encoder(x)
        b = self.bottleneck(p4)
        d = self.decoder(b, e1, e2, e3, e4)
        out = self.out_conv(d)
        return out

PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8"><title>CAMUS · LV</title>
<style>
body{margin:3% auto;width:94%;max-width:1360px;background:#10171e;color:#e8eff3;font:15px system-ui}h1{letter-spacing:-1px}small,p{color:#b9c8d4}label,button,select{margin:4px;padding:8px;border:0;border-radius:6px;background:#243647;color:white}button,select{cursor:pointer}header{position:sticky;top:0;background:#10171ef7;padding:10px 0;z-index:2}
section{display:grid;gap:10px;margin:10px 0}article{background:#1a2631;border-radius:7px;padding:9px}canvas{width:100%;background:black;display:block;margin-top:8px}b{float:right;color:#8addff}em{color:#58edba;font-style:normal}strong{color:#ff995e}
</style>
<h1>좌심실 분할 비교 · <span id="split"></span></h1>
<p id="scores"></p><p>로컬 전용 · 환자 영상이 포함돼 있으므로 공개 저장소에 올리지 마세요. 아래 점수는 현재 가중치로 같은 영상에서 다시 계산한 값입니다.</p>
<header><button onclick="move(-1)">←</button><select id="pid"></select><button onclick="move(1)">→</button>
<select id="sort"><option>환자 순서</option><option>모델 간 최대 Dice 차이순</option><option>최저 Dice 순</option></select>
<select id="mode"><option>경계 비교</option><option>오류 영역</option><option>예측만</option></select>
<span id="legend"></span></header><main id="grid"></main>
<script>
const D=__DATA__, el=id=>document.getElementById(id), pid=el('pid'), mode=el('mode'), sort=el('sort');
const names=D.names, patients=[...new Set(D.rows.map(r=>r.id))], frames=id=>D.rows.filter(r=>r.id===id);
el('split').textContent=D.split.toUpperCase()+' · '+patients.length+'명';
el('scores').textContent=names.map((n,i)=>n+'  '+(D.rows.reduce((a,r)=>a+r.s[i],0)/D.rows.length).toFixed(6)).join('   /   ');
function order(){
 let k=sort.selectedIndex, key=id=>Math.max(...frames(id).map(r=>k===1?Math.max(...r.s)-Math.min(...r.s):-Math.min(...r.s)));
 pid.replaceChildren(...[...patients].sort((a,b)=>k?key(b)-key(a):a.localeCompare(b)).map(id=>new Option(id,id)));draw()
}
function move(i){pid.selectedIndex=(pid.selectedIndex+i+patients.length)%patients.length;draw()}
function paint(card,r,i,m){
 let c=document.createElement('canvas');card.append(c);c.width=c.height=256;
 let ctx=c.getContext('2d'),im=new Image();
 im.onload=()=>{ctx.drawImage(im,0,0);let img=ctx.getImageData(0,0,256,256),a=img.data;
 let bit=(v,j)=>(v.charCodeAt(j>>3)>>(7-(j&7)))&1;
 let g=atob(r.g),p=i<0?g:atob(r.p[i]);
 function edge(v,j){return bit(v,j)&&(!(j%256)||j%256===255||j<256||j>=65280||!bit(v,j-1)||!bit(v,j+1)||!bit(v,j-256)||!bit(v,j+256))}
 for(let j=0;j<65536;j++){
 let gt=bit(g,j),pr=bit(p,j),color=null;
 if(i<0){if(edge(g,j))color=[88,237,186]}
 else if(m===1){if(gt!==pr)color=gt?[90,176,255]:[255,122,68]}
 else if(edge(p,j))color=m===0&&edge(g,j)?[255,255,255]:[255,153,94];
 else if(m===0&&edge(g,j))color=[88,237,186];
 if(color)a.set(color,j*4)
 }ctx.putImageData(img,0,0)};im.src='data:image/png;base64,'+r.x
}
function draw(){
 let m=mode.selectedIndex;
 el('legend').innerHTML=['<em>정답</em> · <strong>예측</strong> · 흰색 일치','<span style="color:#5ab0ff">누락</span> · <strong>과분할</strong>','<strong>예측 경계</strong>'][m];
 el('grid').replaceChildren();
 for(let r of frames(pid.value)){
 let row=document.createElement('section');row.style.gridTemplateColumns='repeat('+(names.length+1)+',minmax(0,1fr))';el('grid').append(row);
 [r.group+' · 정답',...names].forEach((n,k)=>{let a=document.createElement('article');a.textContent=n;row.append(a);
 if(k){let b=document.createElement('b');b.textContent=r.s[k-1].toFixed(4);a.append(b)}paint(a,r,k-1,m)})
 }}
pid.onchange=mode.onchange=draw;sort.onchange=order;order();
</script></html>"""

def encode(data):
    return base64.b64encode(data).decode('ascii')

def maskbits(a):
    return encode(np.packbits(a).tobytes())

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--team',type=Path,default=Path('team_model.pt'))
    parser.add_argument('--split',choices=['val','test'],default='val')
    args=parser.parse_args()
    root=Path('camus_400_50_50')
    folder=root/'camus_preprocessed'
    runs=root/'unet_runs'
    specs=[('U-Net · Base',UNet,runs/'all/baseline/model.pt'),
           ('Attention · Aug3',AttentionUNet,runs/'trial6_attention_only/aug3/model.pt')]
    if args.team.is_file():
        specs.append(('팀원 Attention',TeamAttention,args.team))
    elif args.team!=Path('team_model.pt'):
        raise FileNotFoundError(args.team)
    else:
        print('team_model.pt 없음. 두 모델로 실행합니다.')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    with (folder/'manifest.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=sorted((r for r in csv.DictReader(f) if r['split']==args.split),key=lambda r:int(r['index']))
    x,y=[np.load(folder/f'{args.split}_{key}.npy',allow_pickle=False) for key in ('images','masks')]
    keys={(r['patient_id'],r['view'],r['phase']) for r in rows}
    ids={k[0] for k in keys}
    if (len(ids)!=50 or keys!={(i,v,p) for i in ids for v in ('2CH','4CH') for p in ('ED','ES')}
        or [int(r['index']) for r in rows]!=list(range(200)) or x.shape!=(200,1,256,256)
        or y.shape!=(200,256,256) or not (0<=x.min()<=x.max()<=1) or not np.isin(y,[0,1]).all()
        or not np.array_equal(y.sum((1,2)),[int(r['lv_pixels']) for r in rows])):
        raise ValueError('CAMUS 50명 영상과 정답 마스크의 순서, 크기 또는 값 확인 필요')
    frames=[]
    for r,im,g in zip(rows,x,y):
        png=cv2.imencode('.png',np.rint(im[0]*255).astype('uint8'))[1]
        frames.append(dict(id=r['patient_id'],group=r['view']+' '+r['phase'],x=encode(png),g=maskbits(g),s=[],p=[]))
    for name,cls,path in specs:
        print(name,path,device,flush=True)
        net=cls()
        state=torch.load(path,map_location='cpu',weights_only=True)
        net.load_state_dict(state,strict=True)
        net.to(device).eval()
        for j in range(0,len(x),8):
            z=net(torch.from_numpy(x[j:j+8]).float().to(device))
            if not torch.isfinite(z).all():
                raise ValueError('비정상 모델 출력')
            for i,p in enumerate((z[:,0].sigmoid()>=.5).cpu().numpy(),j):
                den=int(p.sum()+y[i].sum())
                frames[i]['s'].append(2*int((p & y[i]).sum())/den if den else 1.)
                frames[i]['p'].append(maskbits(p))
        print('Dice %.6f'%np.mean([r['s'][-1] for r in frames]))
        del net
    frames.sort(key=lambda r:(r['id'],r['group']))
    data=dict(names=[s[0] for s in specs],split=args.split,rows=frames)
    out=root/f'compare_{args.split}_{len(specs)}.html'
    out.write_text(PAGE.replace('__DATA__',json.dumps(data).replace('<',r'\u003c')),encoding='utf-8')
    print(out.resolve())

if __name__=='__main__':
    main()
