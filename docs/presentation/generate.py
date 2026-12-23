import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from matplotlib.patches import FancyBboxPatch
P=Path(__file__).parent/'generated'
P.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':['NanumGothic','Noto Sans CJK KR','Malgun Gothic','DejaVu Sans'],'font.size':15,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','text.color':'#142438','axes.labelcolor':'#142438','xtick.color':'#142438','ytick.color':'#142438'})
blue='#255A91'; teal='#008C82'; orange='#D58B32'
def save(fig,name):
 fig.savefig(P/(name+'.png'),dpi=250,bbox_inches='tight',pad_inches=.28,facecolor='white'); plt.close(fig)
def bars(df,name,title,ylabel,colors,ylim=None,fmt='%.2f',goal=None):
 df.to_csv(P/(name+'.csv'),encoding='utf-8-sig'); fig,ax=plt.subplots(figsize=(13,6.8)); df.plot.bar(ax=ax,color=colors,width=.64,rot=0,legend=len(df.columns)>1); ax.set_title(title,loc='left',fontsize=23,pad=52); ax.set_ylabel(ylabel); ax.set_xlabel(''); ax.grid(axis='y',alpha=.15); ax.set_axisbelow(True)
 if ylim: ax.set_ylim(*ylim)
 for c in ax.containers: ax.bar_label(c,fmt=fmt,padding=6,fontsize=12,fontweight='bold')
 if goal: ax.axhline(goal,color=orange,linestyle='--',linewidth=1.5,zorder=0,label='목표 5%p')
 if len(df.columns)>1 or goal: ax.legend(frameon=False,loc='lower right',bbox_to_anchor=(1,1.015),ncol=3,fontsize=13)
 save(fig,name)
def table(df,name,title):
 df.to_csv(P/(name+'.csv'),encoding='utf-8-sig',index=False); fig,ax=plt.subplots(figsize=(11,4.5)); ax.axis('off'); ax.set_title(title,loc='left',fontsize=23,pad=18); t=ax.table(cellText=df.values,colLabels=df.columns,cellLoc='center',bbox=[0,0,1,.88]); t.auto_set_font_size(False); t.set_fontsize(16)
 for (r,c),cell in t.get_celld().items():
  cell.set_edgecolor('white'); cell.set_linewidth(2); cell.set_facecolor(blue if r==0 else ('#E1F2EF' if r==len(df) else '#EDF3F8' if r%2 else '#F7FAFC')); cell.get_text().set_color('white' if r==0 else '#142438'); cell.get_text().set_weight('bold' if r in (0,len(df)) else 'normal')
 save(fig,name)
bars(pd.DataFrame({'U-Net':[94.1432,94.2092,94.2831,94.0483],'Attention U-Net':[94.1101,94.2273,94.2572,94.0439]},index=['Baseline','Aug1','Aug2','Aug3']),'01_model_comparison','다중 클래스 모델 비교 | Validation LV Dice','Dice (%)',[blue,teal],(0,115),'%.3f')
df=pd.DataFrame({'Validation':[94.2831,87.0742,89.9960,90.4511],'Test':[93.4144,87.0261,89.0221,89.8209]},index=['LV','MYO','LA','Mean']); bars(df,'02_final_dice_chart','최종 모델 | U-Net Aug2','Dice (%)',[blue,teal],(0,115)); table(pd.DataFrame({'구조':['좌심실 (LV)','심근 (MYO)','좌심방 (LA)','Mean Dice'],'Validation Dice':[f'{x:.4f}%' for x in df.Validation],'Test Dice':[f'{x:.4f}%' for x in df.Test]}),'03_final_dice_table','최종 모델 분할 성능')
bars(pd.DataFrame({'MAE':[9.3332,8.3729,8.2521,8.2209,7.61609]},index=['2CH 단일','4CH 단일','Biplane','중심축','Robust3']),'04_ef_progress','박출률 계산 방식 개선 | Validation 50명','MAE (%p)',[blue],(0,12),goal=5)
bars(pd.DataFrame({'보정 전':[7.61609,5.73121],'보정 후':[5.39473,5.71510]},index=['Validation','Test']),'05_calibration','편향 보정 전후 비교','MAE (%p)',[teal,blue],(0,10),goal=5)
bars(pd.DataFrame({'LV Dice':[94.4855,91.6339,94.6512,92.8871]},index=['2CH ED','2CH ES','4CH ED','4CH ES']),'06_view_dice','단면·시점별 좌심실 분할 성능 | Test','Dice (%)',[teal],(0,115))
table(pd.DataFrame({'지표':['MAE (%p)','Bias (%p)','RMSE (%p)','5%p 이내','계산 성공'],'Validation':['7.616','+5.057','9.438','18 / 50','50 / 50'],'Test':['5.731','+4.429','7.238','27 / 50','50 / 50']}),'07_final_ef_table','최종 박출률 성능 | Robust3 (보정 전)')
