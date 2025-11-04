import argparse
import json
import csv
import datetime as dt
import streamlit as st
import pandas as pd
from typing import Dict
import plotly.graph_objects as go
from earth_mood import run, softmax, emotion_scores, normalize_features, EMOJI

st.set_page_config(page_title="EarthMood", page_icon="🌍", layout="wide")

# タイトルロゴ（任意アップロード）
logo = st.sidebar.file_uploader("タイトルロゴ (PNG/JPG, 任意)", type=["png","jpg","jpeg"])
col_logo, col_title = st.columns([1,3])
with col_logo:
    if logo:
        st.image(logo, use_column_width=True)
    else:
        st.markdown("### **EarthMood**")
with col_title:
    st.title("🌍 今日の地球の感情")
    st.caption("気象要約→“喜・怒・哀・楽”のブレンドを可視化")

# -------- Sidebar: 入力 --------
st.sidebar.header("データ入力")
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--input", "-i", type=str, help="入力JSON/CSVパス")
args, _ = parser.parse_known_args()

up_today = st.sidebar.file_uploader("今日の要約指標 (JSON/CSV)", type=["json", "csv"], key="today")
up_history = st.sidebar.file_uploader("履歴CSV (任意) — 1行1日", type=["csv"], help="date列(YYYY-MM-DD)と特徴量列")

SAMPLE = {
    "global_mean_temp_anomaly": +0.4,
    "precip_anomaly": -2.0,
    "storm_count": 20,
    "extreme_temp_events": 10,
    "drought_area_pct": 12.0,
    "sunshine_anomaly": +0.8,
    "wind_anomaly": +0.1,
    "snowfall_anomaly": +1.0,
    "lightning_count": 30,
}

# -------- ロード関数 --------

def load_today_payload() -> Dict[str, float]:
    # 1) ファイルアップロード
    if up_today is not None:
        name = up_today.name.lower()
        if name.endswith(".csv"):
            text = up_today.read().decode("utf-8")
            reader = csv.DictReader(text.splitlines())
            row = next(reader)
            return {k: float(v) for k, v in row.items() if k and k != "date"}
        else:
            return json.loads(up_today.read().decode("utf-8"))
    # 2) CLI引数
    if args.input:
        if args.input.lower().endswith(".csv"):
            with open(args.input, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                row = next(reader)
                return {k: float(v) for k, v in row.items() if k and k != "date"}
        else:
            with open(args.input, "r", encoding="utf-8") as f:
                return json.load(f)
    # 3) サンプル
    st.info("サンプルデータで表示中。ファイルをアップロードすると置き換わります。")
    return SAMPLE

payload = load_today_payload()

# -------- 本日の推定 --------
text, _scores = run(payload, as_json=False)
probs = softmax(emotion_scores(normalize_features(payload)))
dominant_emo, dominant_val = max(probs.items(), key=lambda kv: kv[1])

# レイアウト
colA, colB = st.columns([1,2])
with colA:
    st.metric(label="支配的感情 / Dominant", value=f"{EMOJI[dominant_emo]} {dominant_emo}")
    st.code(text)

with colB:
    st.subheader("感情ブレンドの視覚表現")
    # レーダー
    radar = go.Figure()
    radar.add_trace(go.Scatterpolar(
        r=[probs.get("喜",0), probs.get("楽",0), probs.get("哀",0), probs.get("怒",0), probs.get("喜",0)],
        theta=["喜","楽","哀","怒","喜"],
        fill='toself',
        name='Emotion Mix'
    ))
    radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0,1])), showlegend=False, margin=dict(l=10,r=10,t=10,b=10))
    st.plotly_chart(radar, use_container_width=True)

    # ドーナツ（割合）
    pie = go.Figure(data=[go.Pie(labels=[f"{EMOJI['喜']} 喜", f"{EMOJI['楽']} 楽", f"{EMOJI['哀']} 哀", f"{EMOJI['怒']} 怒"],
                                  values=[probs.get('喜',0), probs.get('楽',0), probs.get('哀',0), probs.get('怒',0)],
                                  hole=0.5)])
    pie.update_layout(margin=dict(l=10,r=10,t=10,b=10))
    st.plotly_chart(pie, use_container_width=True)

st.divider()

# -------- 特徴量の確認 --------
with st.expander("本日の入力特徴量 (正規化値付)"):
    norm = normalize_features(payload)
    rows = []
    for k in payload.keys():
        rows.append({"feature": k, "value": payload[k], "z_norm": norm.get(k, 0.0)})
    st.dataframe(rows, use_container_width=True)

# -------- 履歴の可視化 & 変化指標 --------
if up_history is not None:
    st.subheader("履歴と変化指標")
    text_csv = up_history.read().decode("utf-8")
    df = pd.read_csv(pd.io.common.StringIO(text_csv))
    # 期待: date 列 + 特徴量列
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.dropna(subset=['date']).sort_values('date').reset_index(drop=True)

    def compute_probs_row(row: pd.Series):
        vec = {k: float(row[k]) for k in row.index if k != "date"}
        p = softmax(emotion_scores(normalize_features(vec)))
        return pd.Series({f"prob_{k}": v for k, v in p.items()})

    probs_df = df.apply(compute_probs_row, axis=1)
    out = pd.concat([df[['date']], probs_df], axis=1)

    # 前日差（デルタ）と7日平均
    for emo in ["喜","楽","哀","怒"]:
        out[f"d1_{emo}"] = out[f"prob_{emo}"].diff()
        out[f"wavg_{emo}"] = out[f"prob_{emo}"].rolling(7, min_periods=3).mean()

    # 最新行をベースにメトリクス
    latest = out.iloc[-1]
    prev = out.iloc[-2] if len(out) >= 2 else None
    c1, c2, c3, c4 = st.columns(4)
    for i,(emo, col) in enumerate(zip(["喜","楽","哀","怒"],[c1,c2,c3,c4])):
        delta = latest[f"d1_{emo}"] if prev is not None else 0.0
        col.metric(label=f"{EMOJI[emo]} {emo}", value=f"{latest[f'prob_{emo}']:.1%}", delta=f"{delta:+.1%} / 前日")

    st.line_chart(out.set_index('date')[["prob_喜","prob_楽","prob_哀","prob_怒"]])
    st.caption("上: 各感情の前日差（メトリクス内）。下: 感情確率の推移。7日移動平均は列 'wavg_*' で利用可。")
