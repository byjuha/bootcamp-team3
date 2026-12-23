from pathlib import Path
import json
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import cv2
from study import (HOME,MODEL,ROOT,RAW,valrows,uploaded,confirmed,attach_ground_truth,
                   local,compute,report_data,values,overlay)
from measure import cfg_ref
from network import load
from cine import viewer

st.set_page_config(page_title='2026 AI 부트캠프 · 3팀',layout='wide')
st.markdown("""<style>
.block-container{max-width:1280px;padding-top:3.6rem;padding-bottom:2rem}
[data-testid=stSidebar]{min-width:258px}
[data-testid=stSidebar] .block-container{padding-top:2rem}
h1,h2,h3{letter-spacing:-.045em}
[data-testid=stMainBlockContainer] [data-testid=stVerticalBlock]{gap:.68rem}
[data-testid=stSidebar] button[kind=primary]{background:#0c685b;border:0}
.heading{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:4px;margin-bottom:5px}
.heading b{font-size:24px;letter-spacing:-1px}
.heading span{font-size:14px;opacity:.78}
.brief{display:flex;align-items:baseline;gap:15px;border-left:4px solid #119b85;border-radius:6px;padding:14px 18px;background:#16988212;line-height:1.6;flex-wrap:wrap}
.brief b{color:#139b85;font-size:15px;white-space:nowrap}.brief span{font-weight:550;font-size:16px}
</style>""",unsafe_allow_html=True)
@st.cache_resource(max_entries=2)
def model(path,stamp):return load(Path(path))

@st.cache_data
def metadata(stamp):return valrows()
manifest=ROOT/'multiclass4/baseline/manifest.csv'
patients=metadata(manifest.stat().st_mtime_ns if manifest.exists() else 0)

methods={'robust3':'Robust3','poly3':'3차 회귀','endpoints':'ED · ES','poly2':'2차 회귀'}
def fmt(x,unit='%',sign=False):
    if x is None or not np.isfinite(x):return '—'
    return (f'{x:+.2f}' if sign else f'{x:.2f}')+unit

with st.sidebar:
    st.markdown('**2026 AI 부트캠프 · 3팀**')
    page=st.radio('메뉴',['좌심실 분석','성능 비교'],horizontal=True,label_visibility='collapsed',key='page')
    st.divider()
    mode=st.radio('영상 선택',['검증 환자','파일 업로드'],horizontal=True,index=0 if patients else 1)
    pid=None;files=[]
    if mode=='검증 환자':
        if patients:pid=st.selectbox('환자 ID',sorted(patients))
        else:st.warning('검증 세트 manifest.csv를 찾을 수 없어요.')

    else:
        files=st.file_uploader('CAMUS 영상 선택',type=['gz','jpg','jpeg','png'],accept_multiple_files=True)
        st.caption('2CH + 4CH Half Sequence · ED → ES')
        with st.expander('다른 입력 방식'):
            st.write('단일 ED·ES 영상 또는 PNG/JPG 한 장은 분할만 지원합니다. 한 단면의 ED와 ES 두 장, 양쪽 단면 네 장도 지원합니다. NIfTI는 원래 파일명을 유지하세요.')
        st.caption('로컬 원본 파일과 일치할 때만 기록 EF를 연결합니다.')
    name='U-Net · Aug2'
    path=MODEL
    st.caption('다중 클래스 U-Net · Aug2')
    run=st.button('분석 시작',type='primary',width='stretch',disabled=not (pid or files) or not path.is_file(),on_click=lambda:st.session_state.update(page='좌심실 분석'))
    if not path.is_file():st.warning('모델 파일이 필요해요. '+str(path))
    st.caption('CAMUS　·　교육용, 진단 불가')
token=(mode,pid,tuple((f.name,f.file_id) for f in files),name,path.stat().st_mtime_ns if path.exists() else None)
if st.session_state.get('token')!=token or run:
    st.session_state.token=token
    st.session_state.pop('result',None)

def analysis():
    if run:
        try:
            with st.spinner('영상을 분할하고 좌심실 용적을 계산하고 있어요.'):
                logs=[]
                ident=pid if pid else confirmed(files)
                data=local(pid,patients[pid],logs) if pid else uploaded(files)
                if not pid and ident:attach_ground_truth(data,ident,patients)
                result=compute(data,model(str(path),path.stat().st_mtime_ns))
                result['log']=logs+result['log']
                # Lookup only after prediction. Recorded EF is never a feature.
                ref,source=cfg_ref(RAW,ident) if ident else (None,'unmatched')
                st.session_state.result=(ident,result,ref,source)
        except Exception as err:
            st.error(str(err) or repr(err));return
    if 'result' not in st.session_state:
        st.subheader('좌심실 분석')
        st.caption('환자를 선택하거나 영상을 올린 뒤 분석 시작을 누르세요.')
        with st.container(border=True):
            st.markdown('**박출률 분석**')
            st.write('같은 환자의 2CH와 4CH 하프 시퀀스를 함께 사용합니다.')
            st.caption('좌심실 면적 · 추정 박출률 · CAMUS 기록값 · 절대오차')
            st.divider()
            st.markdown('**분할 결과 확인**')
            st.write('단일 영상은 좌심실·심근·좌심방을 표시합니다.')
            st.caption('검증 환자는 ED와 ES에서 전문가 정답 마스크와 비교할 수 있습니다.')
        return
    ident,result,ref,source=st.session_state.result
    series=result['series'];key=None;val=None;gap=err=None
    seq=result['t'] is not None
    label='Biplane' if len(result['stacks'])==2 else 'Single-plane'

    if series:
        key='robust3' if 'robust3' in series else 'endpoints'
        y=series[key]
        val,gap,err=values(y,ref)
        if key=='endpoints' and any(len(z[0])>2 for z in result['stacks'].values()):
            st.info('두 단면의 시간 곡선을 사용할 수 없어 ED·ES 두 시점으로 추정했습니다.')
    heading=f"{ident or '업로드 영상'} · {name}"
    if series:heading+=f" · {label} · {methods[key]}"
    st.markdown(f'<div class="heading"><b>좌심실 분석</b><span>{heading}</span></div>',unsafe_allow_html=True)
    if series and (val is None or not 0<val<100):
        st.warning('측정값 검토 필요 · 용적 역전 또는 범위 이탈')
    if not series and any(len(z[0])>1 for z in result['stacks'].values()):
        st.warning('용적 계산 불가 · 분할 결과만 표시합니다.')
    html=viewer(result,key,val,ref)
    if hasattr(st,'iframe'):
        st.iframe(html,height='content')
    else:
        components.html(html,height=780 if any(len(z[0])>1 for z in result['stacks'].values()) else 740,scrolling=True)
    df=pd.DataFrame(result['rows'])
    parts=[]
    if series and val is not None:
        if not 0<val<100:
            parts.append('용적과 박출률을 다시 확인해 주세요.')
        elif ref is None:
            parts.append(f"AI가 추정한 좌심실 박출률은 {fmt(val)}입니다.")
        else:
            parts.append(f"AI가 추정한 좌심실 박출률은 {fmt(val)}이며, 실제 기록값과의 차이는 {fmt(err,'%p')}입니다.")
    elif series or any(len(z[0])>1 for z in result['stacks'].values()):
        parts.append('박출률 산출 불가 · 분할 결과를 확인하세요.')
    elif df['LV 면적 (cm²)'].notna().any():
        parts.append(f"좌심실 내강 면적은 {df['LV 면적 (cm²)'].iloc[0]:.2f} cm²입니다.")
    else:parts.append('좌심실 내강 분할 완료')
    if df['LV Dice'].notna().any():
        parts.append(f"LV Dice {df['LV Dice'].mean():.4f}" if len(df)==1 else f"평균 LV Dice {df['LV Dice'].mean():.4f}")
    st.markdown('<div class="brief"><b>한 줄 리포트</b><span>'+'　·　'.join(parts)+'</span></div>',unsafe_allow_html=True)
    with st.expander('측정 상세 · 면적 · Dice · 용적 곡선'):
        if series:
            st.caption(f"{label}　·　EDV {fmt(y[0],' mL')}　·　ESV {fmt(y[-1],' mL')}　·　예측 − 기록 {fmt(gap,'%p',True)}")
            if ref is None:st.caption('CAMUS 기록 미연결 또는 단면 간 기록 불일치')
            if seq:
                chart=pd.DataFrame({'측정 용적 (mL)':series['endpoints'],'선택한 방식 (mL)':y},index=np.round(result['t']*100,1))
                chart.index.name='수축 진행률 (%)'
                st.line_chart(chart,height=205,color=['#8097AE','#09AF97'])
        st.dataframe(df,hide_index=True,width='stretch',column_config={'LV Dice':st.column_config.NumberColumn(format='%.4f'),'LV 면적 (cm²)':st.column_config.NumberColumn(format='%.2f')})
        st.caption('검증 ED·ES 정답과 연결된 영상에만 Dice가 표시됩니다.')
    with st.expander('CSV · 분할 이미지 저장'):
        cols=st.columns(2 if seq else 1)
        cols[0].download_button('단면별 결과 CSV',df.to_csv(index=False).encode('utf-8-sig'),'views.csv','text/csv')
        if seq:
            curve=pd.DataFrame({'progress':result['t'],**series})
            cols[1].download_button('용적 곡선 CSV',curve.to_csv(index=False).encode('utf-8-sig'),'curve.csv','text/csv')
        for v,(x,m,r) in result['stacks'].items():
            idx=[0,-1] if len(x)>1 else [0]
            png=np.hstack([overlay(x[i],m[i],.32,True) for i in idx])
            st.download_button(f'{v} 분할 이미지 저장',cv2.imencode('.png',png[:,:,::-1])[1].tobytes(),f'{v}.png','image/png',key='png'+v)
    
def compare():
    st.subheader('테스트 Dice')
    st.caption('최종 모델 · Aug2 다중 클래스 U-Net　|　테스트 50명 · 200장')
    groups=pd.read_csv(HOME.parent/'results'/'trial8_test_groups.csv')
    # 각 단면·시점의 표본 수는 50장씩 동일하다.
    keys=['lv','myocardium','la','mean_dice']
    titles=['좌심실 내강','심근','좌심방','세 구조 평균']
    if (len(groups)==4 and set(groups.group)=={'2CH_ED','2CH_ES','4CH_ED','4CH_ES'}
            and groups[keys].apply(lambda col:col.between(0,1)).all().all()):
        avg=groups[keys].mean()
        with st.container(border=True):
            for col,k,title in zip(st.columns(4),keys,titles):
                col.metric(title,f'{avg[k]:.2%}')
    else:
        st.warning('테스트 집계 파일의 단면·시점별 점수를 확인하세요.')

    st.subheader('검증 Dice 비교')
    st.caption('검증 50명 · 200장　|　동일한 증강 조건에서 모델별 비교')
    a=pd.read_csv(HOME.parent/'results'/'trial8.csv')
    target=st.radio('비교 구조',titles,horizontal=True,label_visibility='collapsed')
    k=keys[titles.index(target)]
    tab=a.pivot(index='dataset',columns='model',values=k).loc[['baseline','aug1','aug2','aug3'],['unet','attention']]
    tab.columns=['U-Net','Attention U-Net']
    tab['차이 (Attention − U-Net)']=(tab.iloc[:,1]-tab.iloc[:,0])*100
    tab.index=pd.Index(['Baseline','Aug1','Aug2','Aug3'],name='데이터셋')
    st.dataframe(tab.style.format({'U-Net':'{:.3%}','Attention U-Net':'{:.3%}',
        '차이 (Attention − U-Net)':'{:+.3f}%p'}),width='stretch')

    st.subheader('테스트 박출률 오차')
    st.caption('50명 · 2CH + 4CH Half Sequence · Biplane Simpson · Robust3 · 보정 전')
    audit=json.loads((HOME.parent/'results'/'ef_test.json').read_text(encoding='utf-8'))
    selected=audit['metrics'][0]
    with st.container(border=True):
        c=st.columns(4)
        c[0].metric('평균 절대오차',f"{selected['mae']:.3f} %p")
        c[1].metric('평균 편향',f"{selected['bias']:+.3f} %p")
        c[2].metric('RMSE',f"{selected['rmse']:.3f} %p")
        c[3].metric('오차 5%p 이내',f"{selected['within5']} / {selected['n']}명")
    st.caption(f"계산 완료 50/50명 · 검토 표시 {audit['review']}명 포함 · MAE 목표 5%p 이하 미달")
    with st.expander('보정 전후 비교'):
        frame=pd.DataFrame(audit['metrics']).set_index('method')[['mae','bias','rmse','within5']]
        frame.index=['보정 전 · 웹 기본값','보정 후']
        frame.columns=['MAE (%p)','편향 (%p)','RMSE (%p)','5%p 이내 (명)']
        st.dataframe(frame.style.format({'MAE (%p)':'{:.3f}','편향 (%p)':'{:+.3f}','RMSE (%p)':'{:.3f}'}),width='stretch')
        st.caption('보정 후 MAE 변화 −0.016%p · 환자별 부트스트랩 95% 신뢰구간 −1.835 ~ +1.699%p')
        st.caption('테스트 비교 후 웹 기본값을 정했습니다. 같은 50명으로 얻은 내부 평가 결과입니다.')
    report=report_data()
    st.subheader('박출률 오차 · 검증')
    st.caption('Aug2 U-Net · 검증 50명 · 계산 방식별 비교')
    if not report:
        st.caption('저장소에 기록한 검증 결과입니다.')
        report={'metrics':pd.read_csv(HOME.parent/'results'/'ef_validation.csv').to_dict('records')}
    if report:
        labels={'endpoints':'ED·ES 두 시점','poly2':'2차 회귀','poly3':'3차 회귀',
                'robust3':'Robust3','poly3_cal':'3차 회귀 + 보정','robust3_cal':'Robust3 + 보정'}
        table=pd.DataFrame(report['metrics']).copy()
        table['method']=table['method'].replace(labels)
        table=table.reindex(columns=['method','n','mae','bias','rmse','within5'])
        table.columns=['계산 방식','환자 수','MAE (%p)','편향 (%p)','RMSE (%p)','5%p 이내 (명)']
        st.dataframe(table.style.format({'MAE (%p)':'{:.3f}','편향 (%p)':'{:+.3f}',
            'RMSE (%p)':'{:.3f}'},na_rep='—'),hide_index=True,width='stretch')
        st.caption('보정은 훈련 환자에서 구한 편향을 적용한 결과입니다.')


if page=='성능 비교':compare()
else:analysis()
