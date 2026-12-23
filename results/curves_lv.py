"""Draw trial 8 epoch curves from local history.csv logs. No training or network required."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def render(root):
    fig,axes=plt.subplots(4,2,figsize=(12,12),sharey=True)
    count=0
    for i,stage in enumerate(('baseline','aug1','aug2','aug3')):
        for j,kind in enumerate(('unet','attention')):
            ax=axes[i,j]
            path=root/stage/kind/'history.csv'
            ax.set_title(stage+' / '+kind,loc='left')
            if not path.is_file():
                ax.text(.5,.5,'Missing history',transform=ax.transAxes,ha='center')
                continue
            with path.open(encoding='utf-8-sig') as f:
                rows=list(csv.DictReader(f))
            if not rows:
                continue
            count+=1
            epochs=[int(r['epoch']) for r in rows]
            for key,name,color in [('train_dice','Train mean','#657789'),('val_mean_dice','Validation mean','#cc561a'),('val_lv','Validation LV','#0067ba')]:
                ax.plot(epochs,[float(r[key])*100 for r in rows],label=name,color=color)
            best=max(rows,key=lambda r:float(r['val_lv']))
            ep=int(best['epoch'])
            ax.axvline(ep,color='#0067ba',lw=1,ls=':')
            ax.scatter(ep,100*float(best['val_lv']),s=32,color='#0067ba')
            ax.set_title(f"LV best {ep} / last {epochs[-1]}",loc='right',fontsize=10)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Dice (%)')
            ax.grid(alpha=.16)
            if count==1:
                handles,labels=ax.get_legend_handles_labels()
    if not count:
        raise SystemExit('No history.csv files found in '+str(root))
    fig.legend(handles,labels,ncol=3,loc='upper center')
    fig.tight_layout(rect=(0,0,1,.96))
    fig.savefig(root/'learning_curves.png',dpi=150)
    plt.close(fig)
    print(count,'/ 8 histories loaded',root/'learning_curves.png')

if __name__=='__main__':
    render(Path.cwd()/'camus_400_50_50'/'multiclass_lv_runs')
