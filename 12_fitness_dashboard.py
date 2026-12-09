"""피트니스 운동 이미지 분류 · 도전 실습 C. 결과 대시보드

실행 (VS Code 터미널, 프로젝트 폴더에서):
    pip install streamlit plotly
    streamlit run 12_fitness_dashboard.py

노트북 04~11이 저장한 outputs/ 결과만 읽어 보여 준다. 모델 학습이나 실시간 추론은 하지 않는다.
없는 결과 파일은 건너뛰고 안내 문구만 표시한다.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

OUT = Path('outputs')
KO = ['Y - Exercise', '니푸쉬업', '덤벨 벤트오버 로우', '딥스', '라잉 레그 레이즈', '랫풀 다운',
      '로잉머신', '바벨 데드리프트', '바벨 런지', '바벨 로우', '바이시클 크런치', '케이블 크런치']
EN = ['Y-Exercise', 'Knee push-up', 'DB bent-over row', 'Dips', 'Lying leg raise', 'Lat pulldown',
      'Rowing machine', 'BB deadlift', 'BB lunge', 'BB row', 'Bicycle crunch', 'Cable crunch']
EN2KO = dict(zip(EN, KO))
GROUP = ['덤벨 벤트오버 로우', '바벨 데드리프트', '바벨 로우']
GREY, ACCENT, ACCENT2 = '#9AA3AD', '#2F6FDE', '#E1A15B'
FOLDERS = {'scratch': 'STEP 4 Scratch', 'transfer': 'STEP 5 Transfer', 'improve': 'STEP 8 개선 실험',
           'challenge_a': '도전 A 전략 비교', 'challenge_b': '도전 B 처리 전후'}

def _wide_kw():
    """Streamlit 1.46 이상은 width='stretch', 그 이전은 use_container_width=True."""
    try:
        major, minor = (int(x) for x in st.__version__.split('.')[:2])
    except ValueError:
        return {'use_container_width': True}
    return {'width': 'stretch'} if (major, minor) >= (1, 46) else {'use_container_width': True}


WIDE = _wide_kw()
st.set_page_config(page_title='피트니스 운동 분류 결과 대시보드', page_icon='🏋️', layout='wide')


# ----------------------------------------------------------------- 읽기 도우미
@st.cache_data(show_spinner=False)
def read_csv(rel: str, index_col=None) -> pd.DataFrame | None:
    p = OUT / rel
    if not p.exists():
        return None
    return pd.read_csv(p, encoding='utf-8-sig', index_col=index_col)


@st.cache_data(show_spinner=False)
def read_json(rel: str):
    p = OUT / rel
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


@st.cache_data(show_spinner=False)
def read_text(rel: str) -> str | None:
    p = OUT / rel
    return p.read_text(encoding='utf-8') if p.exists() else None


def missing(what: str, nb: str):
    st.info(f'{what} 결과가 없습니다. 노트북 **{nb}**를 실행하면 표시됩니다.')


def ko(name) -> str:
    return EN2KO.get(str(name), str(name))


def pct(x) -> str:
    return '-' if x is None or pd.isna(x) else f'{x:.4f}'


def show_fig(fig, key=None):
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), font=dict(size=13))
    st.plotly_chart(fig, **WIDE, key=key)


@st.cache_resource(show_spinner='이미지 데이터 연결 중…')
def image_source():
    """fitness_dataset.zip과 메타데이터를 연다. 없으면 None (이미지 없이 표로만 표시)."""
    try:
        import fitness_preprocessing as pp
        src = pp.DataSource(pp.find_data())
        full, _, _ = pp.audit_metadata(src)
        return src, dict(zip(full.image_id, full.image_path))
    except Exception as e:  # 데이터가 없는 PC에서도 대시보드는 열리게
        return None, str(e)


def show_images(rows: pd.DataFrame, caption_fn, n_cols: int = 4):
    src, paths = image_source()
    if src is None:
        st.warning(f'이미지 데이터(fitness_dataset.zip)를 찾지 못해 이미지를 표시하지 않습니다. ({paths})')
        return
    cols = st.columns(n_cols)
    for i, (_, r) in enumerate(rows.iterrows()):
        p = paths.get(r['image_id'])
        with cols[i % n_cols]:
            if p is None:
                st.caption(f"{r['image_id']} (경로 없음)")
                continue
            st.image(src.image(p), caption=caption_fn(r), **WIDE)


def quick_flag() -> bool:
    for rel in ('scratch/summary.json', 'transfer/summary.json', 'improve/final_model.json', 'final/model_card.json'):
        d = read_json(rel)
        if isinstance(d, dict) and d.get('quick_check'):
            return True
    return False


# ----------------------------------------------------------------- 공통 데이터
def history_files() -> dict[str, Path]:
    files = {}
    for folder, label in FOLDERS.items():
        for p in sorted((OUT / folder).glob('*_history.csv')):
            files[f"{label} · {p.name.removesuffix('_history.csv')}"] = p
    return files


def final_info():
    card = read_json('final/model_card.json') or {}
    test = read_json('final/test_metrics.json') or {}
    fm = read_json('improve/final_model.json') or {}
    return card, test, fm


# ----------------------------------------------------------------- 페이지
def page_overview():
    st.title('피트니스 운동 이미지 분류 · 결과 대시보드')
    st.caption('AI Hub 피트니스 자세 이미지(교육용 재분할) · 12개 운동 · ResNet18 · 핵심 지표 Validation Macro F1 · Test는 최종 모델 1회 평가')
    s = read_json('scratch/summary.json') or {}
    t = read_json('transfer/summary.json') or {}
    card, test, fm = final_info()
    val = card.get('validation', {})
    c = st.columns(5)
    c[0].metric('Scratch 최선 (Val F1)', pct(s.get('val_macro_f1')))
    c[1].metric('Transfer 최선 (Val F1)', pct(t.get('val_macro_f1')),
                None if not (s and t) else f"{t['val_macro_f1'] - s['val_macro_f1']:+.4f} vs Scratch")
    c[2].metric('최종 모델 (Val F1)', pct(val.get('macro_f1')))
    c[3].metric('최종 모델 (Test F1)', pct(test.get('test_macro_f1')))
    c[4].metric('Test 클립 정확도', pct(test.get('test_clip_accuracy')))

    st.subheader('단계별 Macro F1')
    steps = []
    if s: steps.append(('STEP 4 Scratch', s.get('val_macro_f1'), 'Validation'))
    if t: steps.append(('STEP 5 Transfer', t.get('val_macro_f1'), 'Validation'))
    ba = read_csv('improve/before_after.csv', index_col=0)
    if ba is not None and len(ba) >= 2:
        steps.append(('STEP 8 개선 전 (base)', ba['val_macro_f1'].iloc[0], 'Validation'))
        steps.append(('STEP 8 개선 후 (combo)', ba['val_macro_f1'].iloc[-1], 'Validation'))
    if val: steps.append(('STEP 9 최종 모델', val.get('macro_f1'), 'Validation'))
    if test: steps.append(('STEP 9 최종 모델', test.get('test_macro_f1'), 'Test (1회)'))
    if steps:
        d = pd.DataFrame(steps, columns=['단계', 'Macro F1', '데이터'])
        d['단계'] = d['단계'] + np.where(d['데이터'] == 'Test (1회)', ' · Test', '')
        fig = px.bar(d, x='단계', y='Macro F1', color='데이터', text='Macro F1',
                     color_discrete_map={'Validation': GREY, 'Test (1회)': ACCENT})
        fig.update_traces(texttemplate='%{text:.3f}', textposition='outside')
        fig.update_layout(title='Scratch → Transfer → 개선 → 최종 (Test는 최종 모델만 1회 평가)', yaxis_range=[0, 1.05])
        show_fig(fig)
    else:
        missing('단계별', '04~09')

    left, right = st.columns(2)
    with left:
        st.subheader('최종 모델')
        if card:
            tr = card.get('training', {})
            st.markdown(f"""
- **모델**: {card.get('architecture', '-')}
- **학습 설정**: {tr.get('strategy', '-')} · 입력 {card.get('preprocessing', {}).get('input_size', '-')} · 증강 {tr.get('augment', '-')} · 클립당 {tr.get('max_per_clip') or '전체'}장
- **체크포인트**: `{card.get('source_checkpoint', card.get('checkpoint', '-'))}`
- **추론 시간**: {card.get('cost', {}).get('inference_ms_batch1', float('nan')):.1f} ms/장 ({card.get('cost', {}).get('inference_device', '-')}) · {card.get('cost', {}).get('model_MB', '-')} MB""")
            for line in card.get('selection', []):
                st.caption(line)
        else:
            missing('최종 모델', '09')
    with right:
        st.subheader('한계')
        for line in card.get('limitations', []) or ['-']:
            st.markdown(f'- {line}')
    found = [f'`{k}`' for k in ['preprocessing', 'scratch', 'transfer', 'comparison', 'improve', 'vlm', 'final', 'challenge_a', 'challenge_b'] if (OUT / k).exists()]
    st.caption('불러온 결과 폴더: ' + (', '.join(found) if found else '없음'))


def page_methods():
    st.title('학습 방식별 평가 지표 비교')
    main = read_csv('comparison/model_comparison_main.csv')
    if main is not None:
        st.subheader('대표 모델 비교 (STEP 6)')
        st.dataframe(main.style.format({c: '{:.4f}' for c in main.columns if main[c].dtype.kind == 'f'}), **WIDE, hide_index=True)
    runs = read_csv('comparison/all_runs.csv')
    if runs is None:
        missing('실험별 비교', '06')
    else:
        st.subheader('모든 실험의 Validation Macro F1')
        runs = runs.sort_values('val_macro_f1')
        fig = px.bar(runs, x='val_macro_f1', y='run', color='방식', orientation='h', text='val_macro_f1',
                     color_discrete_map={'Scratch': GREY, 'Transfer': ACCENT}, hover_data=['strategy', 'best_epoch', 'total_min', 'trainable_params'])
        fig.update_traces(texttemplate='%{text:.3f}', textposition='outside')
        fig.update_layout(title='실험별 Macro F1 (Validation)', xaxis_title='Macro F1', yaxis_title='', height=max(320, 34 * len(runs)), xaxis_range=[0, 1.05])
        show_fig(fig)
        c1, c2 = st.columns(2)
        with c1:
            fig = px.scatter(runs, x='total_min', y='val_macro_f1', color='방식', text='run', color_discrete_map={'Scratch': GREY, 'Transfer': ACCENT})
            fig.update_traces(textposition='top center', marker_size=11)
            fig.update_layout(title='학습 시간 대비 성능', xaxis_title='전체 학습 시간 (분)', yaxis_title='Macro F1')
            show_fig(fig)
        with c2:
            fig = px.scatter(runs, x='trainable_params', y='val_macro_f1', color='방식', text='strategy', log_x=True,
                             color_discrete_map={'Scratch': GREY, 'Transfer': ACCENT})
            fig.update_traces(textposition='top center', marker_size=11)
            fig.update_layout(title='학습 파라미터 수 대비 성능', xaxis_title='학습 파라미터 수 (로그)', yaxis_title='Macro F1')
            show_fig(fig)
    pc = read_csv('comparison/per_class_comparison.csv', index_col=0)
    if pc is not None:
        st.subheader('운동별 F1: Scratch vs Transfer')
        d = pc.melt(id_vars='운동', value_vars=['S_f1', 'T_f1'], var_name='방식', value_name='F1')
        d['방식'] = d['방식'].map({'S_f1': 'Scratch', 'T_f1': 'Transfer'})
        fig = px.bar(d, x='운동', y='F1', color='방식', barmode='group', color_discrete_map={'Scratch': GREY, 'Transfer': ACCENT})
        fig.update_layout(title='운동별 F1 (Validation)', yaxis_range=[0, 1.05], xaxis_title='')
        show_fig(fig)
    sc = read_csv('challenge_a/strategy_comparison.csv')
    if sc is not None:
        st.subheader('Transfer Learning 전략 비교 (도전 A)')
        fig = px.scatter(sc, x='trainable_params', y='val_macro_f1', color='group', symbol='strategy', size='total_min', size_max=30,
                         hover_name='label', log_x=True, hover_data=['best_epoch', 'epochs_run', 'gap@best'])
        fig.update_layout(title='전략별 학습 파라미터 · Macro F1 (원 크기 = 학습 시간)', xaxis_title='학습 파라미터 수 (로그)', yaxis_title='Macro F1')
        show_fig(fig)
        cols = [c for c in ['label', 'group', 'trainable_params', 'input', 'val_macro_f1', 'val_accuracy', 'best_epoch', 'epochs_run',
                            'F1 0.80 도달 epoch', 'F1 0.84 도달 epoch', 'total_min', 'gap@best'] if c in sc.columns]
        st.dataframe(sc[cols], **WIDE, hide_index=True)
        ex = read_csv('challenge_a/extra_training_effect.csv')
        if ex is not None:
            st.caption('추가 학습 효과 (같은 전략에서 한 가지 조건만 변경)')
            st.dataframe(ex, **WIDE, hide_index=True)


def page_loss():
    st.title('Training / Validation Loss')
    files = history_files()
    if not files:
        missing('학습 기록', '04·05·07')
        return
    keys = list(files)
    default = [k for k in keys if any(s in k for s in ['STEP 4', 'STEP 5'])][:2] + [k for k in keys if k.endswith('· combo')]
    pick = st.multiselect('실험 선택 (폴더 · 실험 이름)', keys, default=default or keys[:3])
    if not pick:
        return
    frames = []
    for k in pick:
        h = pd.read_csv(files[k])
        h['실험'] = k
        frames.append(h)
    H = pd.concat(frames, ignore_index=True)
    metric = st.radio('보조 지표', ['val_macro_f1', 'val_accuracy'], horizontal=True,
                      format_func={'val_macro_f1': 'Validation Macro F1', 'val_accuracy': 'Validation Accuracy'}.get)
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        for i, (k, g) in enumerate(H.groupby('실험', sort=False)):
            color = px.colors.qualitative.Set2[i % 8]
            fig.add_scatter(x=g.epoch, y=g.train_loss, name=f'{k} · Train', mode='lines+markers', line=dict(color=color, dash='dot'))
            fig.add_scatter(x=g.epoch, y=g.val_loss, name=f'{k} · Val', mode='lines+markers', line=dict(color=color))
            if 'best' in g:
                b = g[g.best.astype(str) == 'True'].tail(1)
                fig.add_scatter(x=b.epoch, y=b.val_loss, mode='markers', marker=dict(symbol='star', size=14, color=color), showlegend=False,
                                hovertext='best epoch')
        fig.update_layout(title='Loss (점선 = Train, 실선 = Validation, ★ = 저장된 best epoch)', xaxis_title='epoch', yaxis_title='Loss',
                          legend=dict(orientation='h', y=-0.25), height=520)
        log = st.checkbox('Loss 로그 축', value=bool(H.val_loss.max() > 10))
        if log:
            fig.update_yaxes(type='log')
        show_fig(fig)
    with c2:
        fig = px.line(H, x='epoch', y=metric, color='실험', markers=True, color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(title=f'{metric} 변화', yaxis_title=metric, legend=dict(orientation='h', y=-0.25), height=520)
        show_fig(fig)
    st.subheader('과적합 점검 (best epoch 기준)')
    rows = []
    for k, g in H.groupby('실험', sort=False):
        b = g.loc[g.val_macro_f1.idxmax()]
        rows.append({'실험': k, 'epoch 수': int(g.epoch.max()), 'best epoch': int(b.epoch), 'Val Macro F1': b.val_macro_f1,
                     'Val Loss 최저 epoch': int(g.loc[g.val_loss.idxmin()].epoch),
                     'Train−Val 정확도 차이': b.train_accuracy - b.val_accuracy if 'train_accuracy' in g else np.nan})
    st.dataframe(pd.DataFrame(rows).style.format({'Val Macro F1': '{:.4f}', 'Train−Val 정확도 차이': '{:+.3f}'}), **WIDE, hide_index=True)
    st.caption('Val Loss 최저 epoch가 best epoch보다 많이 앞서거나 Train−Val 정확도 차이가 크면 과적합 신호로 본다.')


def confusion_sources():
    srcs = {}
    for folder, label in (('scratch', 'STEP 4 Scratch 최선'), ('transfer', 'STEP 5 Transfer 최선')):
        for p in (OUT / folder).glob('*_confusion.csv'):
            cm = pd.read_csv(p, encoding='utf-8-sig', index_col=0)
            srcs[f"{label} · {p.name.removesuffix('_confusion.csv')} (Validation)"] = cm
    _, test, _ = final_info()
    if test.get('confusion'):
        cm = pd.DataFrame(test['confusion'], index=EN, columns=EN)
        srcs[f"STEP 9 최종 모델 · {test.get('model', '')} (Test)"] = cm
    return srcs


def page_confusion():
    st.title('클래스별 Confusion Matrix')
    srcs = confusion_sources()
    if not srcs:
        missing('Confusion Matrix', '04·05·09')
        return
    c1, c2 = st.columns([3, 1])
    name = c1.selectbox('모델 선택', list(srcs), index=len(srcs) - 1)
    norm = c2.radio('표시', ['행 비율 (Recall)', '장 수'], horizontal=False)
    cm = srcs[name].copy()
    cm.index = [ko(i) for i in cm.index]
    cm.columns = [ko(c) for c in cm.columns]
    val = cm.div(cm.sum(axis=1).replace(0, np.nan), axis=0) if norm.startswith('행') else cm
    fig = px.imshow(val, text_auto='.2f' if norm.startswith('행') else 'd', color_continuous_scale='Blues', aspect='auto',
                    labels=dict(x='예측', y='실제', color='비율' if norm.startswith('행') else '장 수'))
    fig.update_layout(title=f'{name} · 대각선 = 맞힌 비율', height=640)
    show_fig(fig)
    n = cm.values
    off = [(cm.index[i], cm.columns[j], int(n[i, j]), n[i, j] / max(n[i].sum(), 1)) for i in range(len(n)) for j in range(len(n)) if i != j and n[i, j] > 0]
    top = pd.DataFrame(off, columns=['실제', '예측', '장 수', '실제 클래스 중 비율']).sort_values('장 수', ascending=False).head(10)
    tot = n.sum()
    gsum = sum(int(cm.loc[a, b]) for a in GROUP for b in GROUP if a != b and a in cm.index and b in cm.columns)
    m1, m2, m3 = st.columns(3)
    m1.metric('정확도', f'{np.trace(n) / max(tot, 1):.4f}')
    m2.metric('오분류', f'{int(tot - np.trace(n))}장 / {int(tot)}장')
    m3.metric('바벨·덤벨 세 운동 사이 혼동', f'{gsum}장')
    st.subheader('가장 많은 오분류 10개')
    st.dataframe(top.style.format({'실제 클래스 중 비율': '{:.1%}'}), **WIDE, hide_index=True)
    diff = read_csv('comparison/confusion_diff_transfer_minus_scratch.csv', index_col=0)
    if diff is not None:
        with st.expander('Transfer − Scratch 혼동 차이 (STEP 6)'):
            diff.index = [ko(i) for i in diff.index]
            diff.columns = [ko(c) for c in diff.columns]
            lim = max(1, np.abs(diff.values).max())
            fig = px.imshow(diff, text_auto='d', color_continuous_scale='RdBu_r', zmin=-lim, zmax=lim, aspect='auto',
                            labels=dict(x='예측', y='실제', color='차이'))
            fig.update_layout(title='음수(파랑) = Transfer에서 줄어든 혼동', height=600)
            show_fig(fig, key='diff')


def page_mistakes():
    st.title('주요 오분류 이미지 비교')
    tab1, tab2 = st.tabs(['Scratch vs Transfer (STEP 6)', '최종 모델 오분류 (STEP 7 VLM 분석 대상)'])
    with tab1:
        v = read_csv('comparison/val_predictions_both.csv')
        if v is None:
            missing('두 모델 예측', '06')
        else:
            v['실제'] = v.y.map(lambda i: KO[int(i)])
            v['Scratch 예측'] = v.Scratch_pred.map(lambda i: KO[int(i)])
            v['Transfer 예측'] = v.Transfer_pred.map(lambda i: KO[int(i)])
            v['구분'] = np.select([v.Scratch_wrong & v.Transfer_wrong, v.Scratch_wrong & ~v.Transfer_wrong, ~v.Scratch_wrong & v.Transfer_wrong],
                                 ['둘 다 틀림', 'Transfer가 고침', 'Transfer만 틀림'], '둘 다 맞음')
            cnt = v['구분'].value_counts().reindex(['둘 다 맞음', 'Transfer가 고침', '둘 다 틀림', 'Transfer만 틀림']).fillna(0).astype(int)
            cols = st.columns(4)
            for c, (k, n) in zip(cols, cnt.items()):
                c.metric(k, f'{n}장')
            c1, c2, c3 = st.columns(3)
            kind = c1.selectbox('구분', ['둘 다 틀림', 'Transfer가 고침', 'Transfer만 틀림'])
            cls = c2.selectbox('실제 운동', ['전체'] + KO)
            n = c3.slider('표시할 이미지 수', 4, 24, 8, step=4)
            d = v[v['구분'] == kind]
            if cls != '전체':
                d = d[d['실제'] == cls]
            conf_col = 'Transfer_conf' if kind != 'Transfer가 고침' else 'Scratch_conf'
            d = d.sort_values(conf_col, ascending=False)
            st.caption(f'{len(d)}장 중 확신도가 높은 순으로 {min(n, len(d))}장 · 확신도가 높은데 틀린 사례일수록 모델이 체계적으로 헷갈리는 장면이다.')
            if d.empty:
                st.info('해당하는 이미지가 없습니다.')
            else:
                show_images(d.head(n), lambda r: f"실제 {r['실제']}\nScratch → {r['Scratch 예측']} ({r.Scratch_conf:.0%})\n"
                                                 f"Transfer → {r['Transfer 예측']} ({r.Transfer_conf:.0%}) · cam {r.camera} f{r.frame_no}")
                with st.expander('표로 보기'):
                    st.dataframe(d[['image_id', '실제', 'Scratch 예측', 'Scratch_conf', 'Transfer 예측', 'Transfer_conf', 'camera', 'person_id', 'frame_no']],
                                 **WIDE, hide_index=True)
    with tab2:
        res = read_json('vlm/vlm_all_results.json')
        if not res:
            missing('최종 모델 오분류', '08')
        else:
            r = pd.DataFrame(res)
            w = r[~r.correct.astype(bool)].copy()
            pairs = (w.true_name + ' → ' + w.pred_name).value_counts()
            c1, c2 = st.columns([1, 2])
            with c1:
                st.markdown('**오분류 쌍 (분석 대상)**')
                st.dataframe(pairs.rename('장 수').to_frame(), **WIDE)
            with c2:
                pick = st.selectbox('오분류 쌍 선택', ['전체'] + list(pairs.index))
                d = w if pick == '전체' else w[(w.true_name + ' → ' + w.pred_name) == pick]
                d = d.sort_values('conf', ascending=False)
                show_images(d.head(8), lambda x: f"실제 {x.true_name} → 예측 {x.pred_name} ({x.conf:.0%})\nVLM 추정 {x.b_guess} · {x.b_pose_phase}", n_cols=2)


def page_vlm():
    st.title('VLM 분석 결과 요약 (STEP 7)')
    st.caption('VLM 설명은 가설이다. 오분류·정답·무작위 대조군을 비교해 차이가 난 속성만 근거로 삼고, 모델 성능 판단에는 쓰지 않는다.')
    res = read_json('vlm/vlm_all_results.json')
    summ = read_text('vlm/summary.txt')
    if not res:
        missing('VLM 분석', '08')
        return
    r = pd.DataFrame(res)
    if (r.b_reason.astype(str) == '(mock)').all():
        st.warning('mock 응답(QUICK 모드) 결과입니다. 실제 VLM 결과가 아닙니다.')
    r['VLM 정답 일치'] = r.b_guess == r.true_name
    r['VLM도 같은 오답'] = (~r.correct.astype(bool)) & (r.b_guess == r.pred_name)
    gname = {'wrong': '모델 오답', 'correct': '모델 정답', 'random': '무작위 대조군'}
    r['그룹'] = r['group'].map(gname).fillna(r['group'])
    g = r.groupby('그룹').agg(이미지=('image_id', 'size'), VLM_블라인드_정확도=('VLM 정답 일치', 'mean'), VLM도_같은_오답=('VLM도 같은 오답', 'mean')).reset_index()
    c = st.columns(len(g))
    for col, (_, x) in zip(c, g.iterrows()):
        col.metric(f"{x['그룹']} ({x['이미지']}장)", f"{x['VLM_블라인드_정확도']:.0%}", help='VLM이 라벨 없이 맞힌 비율')
    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(g, x='그룹', y='VLM_블라인드_정확도', text='VLM_블라인드_정확도', color='그룹',
                     color_discrete_map={'모델 오답': ACCENT, '모델 정답': GREY, '무작위 대조군': '#C9CED4'})
        fig.update_traces(texttemplate='%{text:.0%}', textposition='outside')
        fig.update_layout(title='VLM 블라인드 추정 정확도 (모델 오답일수록 VLM도 어렵다)', yaxis_tickformat='.0%', yaxis_range=[0, 1.1], showlegend=False)
        show_fig(fig)
    with c2:
        attr = st.selectbox('속성', ['b_pose_phase', 'b_view', 'b_person_visibility', 'b_guess_confidence'],
                            format_func={'b_pose_phase': '자세 단계', 'b_view': '촬영 시점', 'b_person_visibility': '인물 가시성', 'b_guess_confidence': 'VLM 확신'}.get)
        d = r.groupby('그룹')[attr].value_counts(normalize=True).rename('비율').reset_index()
        fig = px.bar(d, x=attr, y='비율', color='그룹', barmode='group',
                     color_discrete_map={'모델 오답': ACCENT, '모델 정답': GREY, '무작위 대조군': '#C9CED4'})
        fig.update_layout(title='그룹별 속성 분포 (오답에서 15%p 이상 많으면 지지된 가설)', yaxis_tickformat='.0%', xaxis_title='')
        show_fig(fig)
    if summ:
        with st.expander('분석 요약 (summary.txt)', expanded=True):
            st.text(summ)
    tbl = read_csv('vlm/vlm_analysis_table.csv')
    if tbl is not None:
        st.subheader('오분류 분석표')
        f1, f2 = st.columns(2)
        grp = f1.multiselect('선정 그룹', sorted(tbl['선정 그룹'].unique()), default=['wrong'] if 'wrong' in set(tbl['선정 그룹']) else None)
        status = f2.multiselect('검증 상태', sorted(tbl['검증 상태'].astype(str).unique()))
        d = tbl[tbl['선정 그룹'].isin(grp)] if grp else tbl
        if status:
            d = d[d['검증 상태'].astype(str).isin(status)]
        st.dataframe(d, **WIDE, hide_index=True, height=360)


def page_final():
    st.title('최종 모델 및 개선 효과')
    card, test, fm = final_info()
    t1, t2, t3, t4 = st.tabs(['최종 모델 선정 (STEP 9)', '개선 실험 (STEP 8)', '클래스별 성능', '데이터 품질 처리 (도전 B)'])
    with t1:
        sc = read_csv('final/candidate_scorecard.csv')
        if sc is None:
            missing('후보 평가표', '09')
        else:
            import re
            pick = [m.group(1) for line in card.get('selection', []) if (m := re.search(r'최종 모델:\s*([A-Za-z0-9]+)', line))]
            chosen = str(card.get('training', {}).get('run', ''))
            if pick:
                sc['최종'] = sc['id'].astype(str) == pick[-1]
            else:
                sc['최종'] = sc['name'].astype(str).str.contains(chosen, regex=False) if chosen else False
            fig = go.Figure()
            fig.add_bar(x=sc['id'] + ' ' + sc['stage'], y=sc.val_macro_f1, marker_color=np.where(sc['최종'], ACCENT, GREY),
                        text=sc.val_macro_f1.map('{:.3f}'.format), textposition='outside', hovertext=sc['name'], name='Macro F1')
            if 'seed_std' in sc and sc.seed_std.notna().any():
                fig.data[0].error_y = dict(type='data', array=sc.seed_std.fillna(0), visible=True)
            fig.update_layout(title='후보별 Validation Macro F1 (파랑 = 최종 선정, 오차 막대 = seed 표준편차)', yaxis_range=[0, 1.05], showlegend=False)
            show_fig(fig)
            cols = [c for c in ['id', 'stage', 'name', 'val_macro_f1', 'seed_mean', 'seed_std', 'clip_acc', 'min_recall', 'min_recall_class',
                                'bbrow_recall', 'group_confusion', 'gap', 'train_min', 'infer_ms', 'model_MB'] if c in sc.columns]
            st.dataframe(sc[cols], **WIDE, hide_index=True)
            for line in card.get('selection', []):
                st.markdown(f'- {line}')
        if test:
            st.subheader('Test 결과 (최종 모델 1회 평가)')
            c = st.columns(4)
            c[0].metric('Test Macro F1', pct(test.get('test_macro_f1')),
                        None if not card.get('validation') else f"{test['test_macro_f1'] - card['validation']['macro_f1']:+.4f} vs Val")
            c[1].metric('Test Accuracy', pct(test.get('test_accuracy')))
            c[2].metric('Test 클립 정확도', pct(test.get('test_clip_accuracy')))
            c[3].metric('세 운동 혼동', f"{test.get('test_group_confusion', '-')}장")
            cam = test.get('per_camera_accuracy')
            if cam:
                d = pd.Series(cam, name='정확도').rename_axis('카메라').reset_index()
                fig = px.bar(d, x='카메라', y='정확도', text='정확도', color_discrete_sequence=[GREY])
                fig.update_traces(texttemplate='%{text:.3f}', textposition='outside')
                fig.update_layout(title='카메라별 Test 정확도', yaxis_range=[0, 1.1])
                show_fig(fig)
    with t2:
        v = read_csv('improve/verdicts.csv')
        if v is None:
            missing('개선 실험', '07 (과제 STEP 8)')
        else:
            v = v.sort_values('ΔF1')
            fig = px.bar(v, x='ΔF1', y='changed', orientation='h', color='판정', text='ΔF1', hover_data=v.columns)
            fig.add_vrect(x0=-0.01, x1=0.01, fillcolor=GREY, opacity=0.15, line_width=0, annotation_text='seed 흔들림 ±0.01', annotation_position='top')
            fig.update_traces(texttemplate='%{text:+.4f}', textposition='outside')
            fig.update_layout(title='한 가지씩 바꾼 개선 실험의 ΔF1 (기준 base 대비, Validation)', yaxis_title='', xaxis_title='ΔMacro F1')
            show_fig(fig)
            st.dataframe(v, **WIDE, hide_index=True)
        ss = read_csv('improve/seed_stability.csv')
        if ss is not None:
            fig = px.strip(ss, x='family', y='val_macro_f1', color='family', hover_data=['run', 'seed'])
            means = ss.groupby('family').val_macro_f1.agg(['mean', 'std']).reset_index()
            fig.add_scatter(x=means.family, y=means['mean'], mode='markers', marker=dict(symbol='line-ew-open', size=40, color='black'), name='평균')
            fig.update_traces(marker_size=12, selector=dict(type='box'))
            fig.update_layout(title='seed 안정성 (점 = seed, 가로선 = 평균)', xaxis_title='', yaxis_title='Macro F1', showlegend=False)
            show_fig(fig)
            st.dataframe(means.rename(columns={'mean': 'Macro F1 평균', 'std': '표준편차'}), **WIDE, hide_index=True)
    with t3:
        ba = read_csv('improve/before_after_per_class.csv', index_col=0)
        tp = read_csv('final/test_per_class_metrics.csv', index_col=0)
        if ba is not None:
            d = ba.copy()
            d.index = [ko(i) for i in d.index]
            d = d.sort_values('before_f1')
            fig = go.Figure()
            fig.add_bar(y=d.index, x=d.before_f1, orientation='h', name='개선 전 (base)', marker_color=GREY)
            fig.add_bar(y=d.index, x=d.after_f1, orientation='h', name='개선 후 (combo)', marker_color=ACCENT)
            fig.update_layout(title='STEP 8 개선 전후 운동별 F1 (Validation)', barmode='group', height=560, xaxis_range=[0, 1.05])
            show_fig(fig)
        if tp is not None:
            d = tp.sort_values('f1')
            fig = go.Figure()
            fig.add_bar(y=d['운동'], x=d.val_f1, orientation='h', name='Validation', marker_color=GREY)
            fig.add_bar(y=d['운동'], x=d.f1, orientation='h', name='Test', marker_color=ACCENT)
            fig.update_layout(title='최종 모델 운동별 F1: Validation vs Test', barmode='group', height=560, xaxis_range=[0, 1.05])
            show_fig(fig)
            st.dataframe(tp, **WIDE, hide_index=True)
        if ba is None and tp is None:
            missing('클래스별 성능', '07·09')
    with t4:
        b = read_csv('challenge_b/before_after.csv')
        stv = read_csv('challenge_b/stress.csv')
        if stv is None:
            stv = read_csv('challenge_b/stress_quick.csv')
        if b is None and stv is None:
            missing('데이터 품질 분석', '11 (도전 B)')
        if b is not None:
            fig = px.strip(b, x='family', y='Macro F1', color='family', hover_data=['seed'],
                           color_discrete_map={'처리 전': GREY, '처리 후 (검토 제외)': ACCENT, '대조군 (무작위 제외)': ACCENT2})
            m = b.groupby('family', sort=False)['Macro F1'].agg(['mean', 'std']).reset_index()
            fig.add_scatter(x=m.family, y=m['mean'], mode='markers', marker=dict(symbol='line-ew-open', size=50, color='black'), name='평균')
            fig.update_traces(marker_size=12)
            fig.update_layout(title='사람이 검토해 제외한 이미지 처리 전후 (점 = seed, 가로선 = 평균)', showlegend=False, xaxis_title='')
            show_fig(fig)
            st.dataframe(m.rename(columns={'mean': 'Macro F1 평균', 'std': '표준편차'}), **WIDE, hide_index=True)
            s = read_text('challenge_b/summary.txt')
            if s:
                st.caption([l for l in s.splitlines() if '처리 전후' in l][0] if any('처리 전후' in l for l in s.splitlines()) else '')
        if stv is not None:
            fig = px.line(stv, x='수준', y='Macro F1', color='조건', markers=True, facet_col='조건', facet_col_wrap=5)
            fig.update_xaxes(matches=None, title='')
            fig.for_each_annotation(lambda a: a.update(text=a.text.split('=')[-1]))
            fig.update_layout(title='품질 저하 스트레스 테스트 (같은 모델·같은 Validation 이미지)', showlegend=False, height=380)
            show_fig(fig)


PAGES = {'개요': page_overview, '학습 방식별 비교': page_methods, 'Loss 곡선': page_loss, 'Confusion Matrix': page_confusion,
         '오분류 이미지': page_mistakes, 'VLM 분석': page_vlm, '최종 모델·개선 효과': page_final}

with st.sidebar:
    st.header('🏋️ 운동 분류 결과')
    page = st.radio('페이지', list(PAGES), label_visibility='collapsed')
    st.divider()
    st.caption(f'결과 폴더: `{OUT.resolve()}`')
    if not OUT.exists():
        st.error('outputs 폴더가 없습니다. 프로젝트 폴더에서 실행하세요.')
    if quick_flag():
        st.warning('QUICK 모드 결과가 섞여 있습니다. 수치는 의미가 없습니다.')
    if st.button('결과 다시 읽기'):
        st.cache_data.clear()
        st.rerun()

if OUT.exists():
    PAGES[page]()
