"""Demo Streamlit:  streamlit run app.py"""
import os

import pandas as pd
import streamlit as st

import config
from infer import Predictor
from utils import count_params

st.set_page_config(page_title='Phân loại cảm xúc review khách sạn', page_icon='🏨', layout='centered')

EXAMPLES = [
    'phòng sạch sẽ , nhân viên lễ tân rất nhiệt tình .',
    'điều hòa kêu to cả đêm , không ngủ được .',
    'vi tri ngay trung tam , di bo ra cho dem rat gan',
    'phòng rộng rãi nhưng wifi rất yếu .',
    'remote hết pin nhưng nhân viên mang pin mới lên ngay .',
]


@st.cache_resource
def get_predictor(path):
    return Predictor(path)


st.title('🏨 Phân loại cảm xúc review khách sạn')
st.caption('Transformer kiểu GPT tự huấn luyện trên review tiếng Việt (có dấu và không dấu) · 0 = Chê, 1 = Khen')

if not os.path.exists(config.CKPT_PATH):
    st.error(f'Chưa có checkpoint `{config.CKPT_PATH}`. Chạy `python train.py` trước, '
             'hoặc chép file checkpoint.pth tải từ Colab vào đường dẫn này.')
    st.stop()

predictor = get_predictor(config.CKPT_PATH)

with st.sidebar:
    st.header('Thông tin mô hình')
    ck, cfg = predictor.ckpt, predictor.cfg
    st.metric('Dev accuracy', f"{ck['dev_accuracy']:.2%}" if 'dev_accuracy' in ck else '—')
    st.write(f"- Epoch tốt nhất: **{ck.get('epoch', '—')}**")
    st.write(f'- Số tham số: **{count_params(predictor.model):,}**')
    st.write(f'- Vocab: **{len(predictor.vocab):,}** từ')
    st.write(f"- {cfg['n_layer']} layer · {cfg['n_head']} head · n_embb {cfg['n_embb']} · block {cfg['block_size']}")
    st.caption(f'Thiết bị: {config.device}')

st.subheader('Nhập review')
if 'text' not in st.session_state:
    st.session_state.text = EXAMPLES[0]
cols = st.columns(len(EXAMPLES))
for i, (col, ex) in enumerate(zip(cols, EXAMPLES)):
    if col.button(f'Ví dụ {i + 1}', use_container_width=True, help=ex):
        st.session_state.text = ex

text = st.text_area('Mỗi dòng là một review', key='text', height=140)
lines = [line.strip() for line in text.splitlines() if line.strip()]

if st.button('Phân tích', type='primary', disabled=not lines):
    results = predictor.predict(lines)
    if len(results) == 1:
        r = results[0]
        good = r['label'] == 'Positive'
        (st.success if good else st.error)(
            f"**{'😊 Khen (Positive)' if good else '😞 Chê (Negative)'}** · độ tin cậy {r['confidence']:.2%}")
        for name, p in r['probs'].items():
            st.write(f'{name}: {p:.2%}')
            st.progress(p)
        unk = predictor.unknown_words(r['text'])
        if unk:
            st.caption('Từ không có trong vocab (mô hình bỏ qua nghĩa): ' + ', '.join(unk))
    else:
        df = pd.DataFrame([{'Review': r['text'],
                            'Dự đoán': '😊 Khen' if r['label'] == 'Positive' else '😞 Chê',
                            'Độ tin cậy': r['confidence']} for r in results])
        st.dataframe(df, use_container_width=True, hide_index=True,
                     column_config={'Độ tin cậy': st.column_config.ProgressColumn(format='%.2f', min_value=0, max_value=1)})
        st.write(f"Khen: **{sum(r['label'] == 'Positive' for r in results)}** · "
                 f"Chê: **{sum(r['label'] == 'Negative' for r in results)}**")
