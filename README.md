# EarthMood (Streamlit)

地球の気象要約から「喜・怒・哀・楽」のブレンドを可視化するデモ。

## ローカル実行
```bash
pip install -r requirements.txt
streamlit run app_streamlit.py
```

## デプロイ (Streamlit Community Cloud)
1. このフォルダを GitHub に push（例: リポ名 `earthmood-app`）。
2. https://share.streamlit.io → New app → リポ/ブランチ/`app_streamlit.py` を指定 → Deploy。
3. 発行された `https://<your-app>.streamlit.app` を共有。

## 使い方
- 左サイドバーから **ロゴ画像** と **今日の要約JSON/CSV** をアップロード。
- 履歴CSVをアップすれば、前日差・7日平均の推移を表示。
