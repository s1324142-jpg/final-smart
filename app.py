
import io
import math
import warnings
from dataclasses import dataclass
from typing import Dict, List, Tuple

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="音声データ品質分析AI",
    page_icon="🎙️",
    layout="wide",
)

# -----------------------------
# デザイン
# -----------------------------
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        margin-bottom: 0.25rem;
    }
    .sub-title {
        color: #666;
        margin-bottom: 1.5rem;
    }
    .quality-good {
        padding: 0.45rem 0.75rem;
        border-radius: 0.5rem;
        background: #eaf7ee;
        font-weight: 700;
    }
    .quality-warn {
        padding: 0.45rem 0.75rem;
        border-radius: 0.5rem;
        background: #fff6df;
        font-weight: 700;
    }
    .quality-bad {
        padding: 0.45rem 0.75rem;
        border-radius: 0.5rem;
        background: #fdeaea;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# 音声処理
# -----------------------------
EPS = 1e-10


@dataclass
class AudioItem:
    name: str
    y: np.ndarray
    sr: int


def to_mono(audio: np.ndarray) -> np.ndarray:
    """ステレオ音声をモノラル化する。"""
    if audio.ndim == 1:
        return audio.astype(np.float32)
    return np.mean(audio, axis=1).astype(np.float32)


def load_uploaded_audio(uploaded_file) -> AudioItem:
    """StreamlitのUploadedFileから音声を読み込む。"""
    raw = uploaded_file.getvalue()
    data, sr = sf.read(io.BytesIO(raw), always_2d=False)
    y = to_mono(np.asarray(data))

    if len(y) == 0:
        raise ValueError("音声データが空です。")

    # 極端に大きな値を避ける
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    max_abs = np.max(np.abs(y))
    if max_abs > 1.0:
        y = y / max_abs

    return AudioItem(name=uploaded_file.name, y=y, sr=int(sr))


def db_from_amplitude(value: float) -> float:
    return float(20.0 * np.log10(max(value, EPS)))


def calculate_silence_ratio(y: np.ndarray, sr: int, threshold_db: float = -40.0) -> float:
    """フレームごとのRMSから無音率を計算する。"""
    frame_length = min(2048, max(256, len(y)))
    hop_length = max(128, frame_length // 4)

    rms = librosa.feature.rms(
        y=y,
        frame_length=frame_length,
        hop_length=hop_length,
        center=True,
    )[0]

    rms_db = librosa.amplitude_to_db(rms + EPS, ref=1.0)
    return float(np.mean(rms_db < threshold_db))


def estimate_noise_score(y: np.ndarray) -> float:
    """
    スペクトル平坦度を利用した簡易ノイズスコア。
    値が高いほどホワイトノイズに近い傾向。
    """
    if len(y) < 512:
        return 0.0
    flatness = librosa.feature.spectral_flatness(y=y)[0]
    return float(np.mean(flatness))


def estimate_pitch(y: np.ndarray, sr: int) -> float:
    """YIN法で基本周波数の中央値を推定する。"""
    if len(y) < sr // 2:
        return np.nan

    fmin = max(50.0, librosa.note_to_hz("C2"))
    fmax = min(sr / 2 - 1, librosa.note_to_hz("C7"))

    try:
        f0 = librosa.yin(
            y,
            fmin=fmin,
            fmax=fmax,
            sr=sr,
        )
        valid = f0[np.isfinite(f0)]
        if len(valid) == 0:
            return np.nan
        return float(np.median(valid))
    except Exception:
        return np.nan


def extract_features(item: AudioItem, silence_threshold_db: float) -> Dict[str, float]:
    y, sr = item.y, item.sr
    duration = len(y) / sr

    rms = float(np.sqrt(np.mean(np.square(y)) + EPS))
    peak = float(np.max(np.abs(y)))
    rms_db = db_from_amplitude(rms)
    peak_db = db_from_amplitude(peak)

    silence_ratio = calculate_silence_ratio(
        y,
        sr,
        threshold_db=silence_threshold_db,
    )

    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=y)[0]))
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)[0]))
    bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]))
    rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)[0]))
    noise_score = estimate_noise_score(y)
    pitch_hz = estimate_pitch(y, sr)

    clipping_ratio = float(np.mean(np.abs(y) >= 0.99))

    return {
        "ファイル名": item.name,
        "長さ(秒)": round(duration, 3),
        "サンプリングレート": sr,
        "平均音量(dBFS)": round(rms_db, 2),
        "最大音量(dBFS)": round(peak_db, 2),
        "無音率": round(silence_ratio, 4),
        "ノイズスコア": round(noise_score, 5),
        "基本周波数(Hz)": round(pitch_hz, 2) if np.isfinite(pitch_hz) else np.nan,
        "ゼロ交差率": round(zcr, 5),
        "スペクトル重心(Hz)": round(centroid, 2),
        "帯域幅(Hz)": round(bandwidth, 2),
        "ロールオフ(Hz)": round(rolloff, 2),
        "クリッピング率": round(clipping_ratio, 5),
    }


def rule_reasons(row: pd.Series, settings: Dict[str, float]) -> List[str]:
    reasons = []

    if row["長さ(秒)"] < settings["min_duration"]:
        reasons.append("音声が短すぎる")
    if row["長さ(秒)"] > settings["max_duration"]:
        reasons.append("音声が長すぎる")
    if row["平均音量(dBFS)"] < settings["min_rms_db"]:
        reasons.append("平均音量が小さい")
    if row["最大音量(dBFS)"] > settings["max_peak_db"]:
        reasons.append("音割れの可能性")
    if row["無音率"] > settings["max_silence_ratio"]:
        reasons.append("無音区間が多い")
    if row["ノイズスコア"] > settings["max_noise_score"]:
        reasons.append("ノイズが多い可能性")
    if row["クリッピング率"] > settings["max_clipping_ratio"]:
        reasons.append("クリッピングが多い")

    return reasons


def run_ai_detection(
    df: pd.DataFrame,
    contamination: float,
    settings: Dict[str, float],
) -> pd.DataFrame:
    result = df.copy()

    feature_cols = [
        "長さ(秒)",
        "平均音量(dBFS)",
        "最大音量(dBFS)",
        "無音率",
        "ノイズスコア",
        "ゼロ交差率",
        "スペクトル重心(Hz)",
        "帯域幅(Hz)",
        "ロールオフ(Hz)",
        "クリッピング率",
    ]

    X = result[feature_cols].replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True)).fillna(0.0)

    if len(result) >= 5:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model = IsolationForest(
            n_estimators=250,
            contamination=contamination,
            random_state=42,
        )
        pred = model.fit_predict(X_scaled)
        raw_score = -model.score_samples(X_scaled)

        min_s, max_s = float(raw_score.min()), float(raw_score.max())
        if max_s - min_s < EPS:
            normalized = np.zeros_like(raw_score)
        else:
            normalized = (raw_score - min_s) / (max_s - min_s)

        result["AI異常度"] = np.round(normalized, 4)
        result["AI外れ値"] = pred == -1
    else:
        # ファイルが少ない場合は機械学習が不安定なのでルールのみ
        result["AI異常度"] = 0.0
        result["AI外れ値"] = False

    reasons_all = []
    labels = []

    for _, row in result.iterrows():
        reasons = rule_reasons(row, settings)

        if bool(row["AI外れ値"]):
            reasons.append("他の音声と特徴が大きく異なる")

        if len(reasons) >= 3 or (
            row["AI異常度"] >= 0.80 and len(reasons) >= 1
        ):
            label = "除外候補"
        elif len(reasons) >= 1 or row["AI異常度"] >= 0.60:
            label = "要確認"
        else:
            label = "使用推奨"

        reasons_all.append("、".join(reasons) if reasons else "問題なし")
        labels.append(label)

    result["主な問題"] = reasons_all
    result["判定"] = labels

    return result


def build_summary(df: pd.DataFrame) -> str:
    total = len(df)
    good = int((df["判定"] == "使用推奨").sum())
    warn = int((df["判定"] == "要確認").sum())
    bad = int((df["判定"] == "除外候補").sum())

    problem_texts = df.loc[df["主な問題"] != "問題なし", "主な問題"].tolist()
    joined = "、".join(problem_texts)

    common = []
    for key in [
        "無音区間が多い",
        "平均音量が小さい",
        "ノイズが多い可能性",
        "音割れの可能性",
        "音声が短すぎる",
        "音声が長すぎる",
        "クリッピングが多い",
    ]:
        count = joined.count(key)
        if count > 0:
            common.append((key, count))

    common.sort(key=lambda x: x[1], reverse=True)

    text = (
        f"全{total}ファイルを分析しました。"
        f"使用推奨は{good}件、要確認は{warn}件、除外候補は{bad}件です。"
    )

    if common:
        issue, count = common[0]
        text += f" 最も多い問題は「{issue}」で、{count}件確認されました。"

    if bad > 0:
        text += " 除外候補は学習前に再録音、無音除去、ノイズ除去などを検討してください。"
    elif warn > 0:
        text += " 要確認ファイルを個別再生し、学習データとして使用できるか確認してください。"
    else:
        text += " 大きな問題は検出されませんでした。"

    return text


def plot_waveform(item: AudioItem):
    fig, ax = plt.subplots(figsize=(12, 3))
    times = np.arange(len(item.y)) / item.sr
    ax.plot(times, item.y, linewidth=0.7)
    ax.set_title("波形")
    ax.set_xlabel("時間（秒）")
    ax.set_ylabel("振幅")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def plot_spectrogram(item: AudioItem):
    fig, ax = plt.subplots(figsize=(12, 4))
    D = librosa.stft(item.y)
    S_db = librosa.amplitude_to_db(np.abs(D) + EPS, ref=np.max)
    img = librosa.display.specshow(
        S_db,
        sr=item.sr,
        x_axis="time",
        y_axis="hz",
        ax=ax,
    )
    ax.set_title("スペクトログラム")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    fig.tight_layout()
    return fig


# -----------------------------
# 画面
# -----------------------------
st.markdown('<div class="main-title">🎙️ 音声データ品質分析AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">RVC・GPT-SoVITSなどの学習用音声を、可視化と機械学習で点検します。</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("分析設定")

    uploaded_files = st.file_uploader(
        "WAVファイルをアップロード",
        type=["wav"],
        accept_multiple_files=True,
        help="複数選択できます。",
    )

    st.subheader("判定基準")
    silence_threshold_db = st.slider(
        "無音判定しきい値（dBFS）",
        min_value=-70,
        max_value=-20,
        value=-40,
        step=1,
    )

    min_duration = st.number_input(
        "短すぎると判定する秒数",
        min_value=0.1,
        max_value=10.0,
        value=0.5,
        step=0.1,
    )

    max_duration = st.number_input(
        "長すぎると判定する秒数",
        min_value=1.0,
        max_value=120.0,
        value=15.0,
        step=1.0,
    )

    min_rms_db = st.slider(
        "小さすぎる平均音量（dBFS）",
        min_value=-60,
        max_value=-5,
        value=-35,
        step=1,
    )

    max_peak_db = st.slider(
        "大きすぎる最大音量（dBFS）",
        min_value=-10.0,
        max_value=0.0,
        value=-0.5,
        step=0.1,
    )

    max_silence_ratio = st.slider(
        "許容する最大無音率",
        min_value=0.0,
        max_value=1.0,
        value=0.35,
        step=0.05,
    )

    max_noise_score = st.slider(
        "許容する最大ノイズスコア",
        min_value=0.0,
        max_value=1.0,
        value=0.20,
        step=0.01,
    )

    max_clipping_ratio = st.slider(
        "許容する最大クリッピング率",
        min_value=0.0,
        max_value=0.2,
        value=0.01,
        step=0.005,
    )

    contamination = st.slider(
        "AIが外れ値とみなす割合",
        min_value=0.05,
        max_value=0.40,
        value=0.15,
        step=0.05,
    )

if not uploaded_files:
    st.info("左側のサイドバーから、WAVファイルを複数アップロードしてください。")

    st.markdown(
        """
        ### このアプリでできること

        - 音声時間・音量・無音率・ノイズ傾向を数値化
        - 波形とスペクトログラムを表示
        - Isolation Forestで他の音声と大きく異なるファイルを検出
        - 使用推奨・要確認・除外候補に分類
        - 分析結果をCSVで保存
        """
    )
    st.stop()

settings = {
    "min_duration": float(min_duration),
    "max_duration": float(max_duration),
    "min_rms_db": float(min_rms_db),
    "max_peak_db": float(max_peak_db),
    "max_silence_ratio": float(max_silence_ratio),
    "max_noise_score": float(max_noise_score),
    "max_clipping_ratio": float(max_clipping_ratio),
}

audio_items: List[AudioItem] = []
feature_rows: List[Dict[str, float]] = []
errors: List[str] = []

progress = st.progress(0, text="音声を読み込んでいます...")

for i, uploaded_file in enumerate(uploaded_files):
    try:
        item = load_uploaded_audio(uploaded_file)
        audio_items.append(item)
        feature_rows.append(
            extract_features(
                item,
                silence_threshold_db=float(silence_threshold_db),
            )
        )
    except Exception as e:
        errors.append(f"{uploaded_file.name}: {e}")

    progress.progress(
        (i + 1) / len(uploaded_files),
        text=f"分析中: {uploaded_file.name}",
    )

progress.empty()

if errors:
    with st.expander("読み込めなかったファイル"):
        for error in errors:
            st.error(error)

if not feature_rows:
    st.error("分析できる音声ファイルがありませんでした。")
    st.stop()

df = pd.DataFrame(feature_rows)
result_df = run_ai_detection(
    df,
    contamination=float(contamination),
    settings=settings,
)

audio_map = {item.name: item for item in audio_items}

# -----------------------------
# ダッシュボード
# -----------------------------
total_duration = float(result_df["長さ(秒)"].sum())
avg_duration = float(result_df["長さ(秒)"].mean())
avg_rms = float(result_df["平均音量(dBFS)"].mean())
good_count = int((result_df["判定"] == "使用推奨").sum())
warn_count = int((result_df["判定"] == "要確認").sum())
bad_count = int((result_df["判定"] == "除外候補").sum())

st.subheader("分析結果")

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("ファイル数", f"{len(result_df)}")
c2.metric("合計時間", f"{total_duration:.1f}秒")
c3.metric("平均時間", f"{avg_duration:.2f}秒")
c4.metric("平均音量", f"{avg_rms:.1f} dBFS")
c5.metric("使用推奨", f"{good_count}")
c6.metric("要確認・除外", f"{warn_count + bad_count}")

if len(result_df) < 5:
    st.warning(
        "ファイル数が5件未満のため、Isolation Forestによる外れ値検出は行わず、ルール判定のみ使用しています。"
    )

# -----------------------------
# AI総評
# -----------------------------
st.subheader("AI総評")
st.success(build_summary(result_df))

# -----------------------------
# グラフ
# -----------------------------
st.subheader("データ可視化")

tab1, tab2, tab3, tab4 = st.tabs(
    ["音声時間", "音量", "無音率", "異常度"]
)

with tab1:
    st.bar_chart(
        result_df.set_index("ファイル名")[["長さ(秒)"]],
        use_container_width=True,
    )

with tab2:
    st.bar_chart(
        result_df.set_index("ファイル名")[["平均音量(dBFS)", "最大音量(dBFS)"]],
        use_container_width=True,
    )

with tab3:
    silence_view = result_df.set_index("ファイル名")[["無音率"]].copy()
    st.bar_chart(silence_view, use_container_width=True)

with tab4:
    st.bar_chart(
        result_df.set_index("ファイル名")[["AI異常度"]],
        use_container_width=True,
    )

# -----------------------------
# 一覧
# -----------------------------
st.subheader("音声一覧")

display_cols = [
    "ファイル名",
    "長さ(秒)",
    "平均音量(dBFS)",
    "最大音量(dBFS)",
    "無音率",
    "ノイズスコア",
    "基本周波数(Hz)",
    "AI異常度",
    "主な問題",
    "判定",
]

st.dataframe(
    result_df[display_cols],
    use_container_width=True,
    hide_index=True,
)

csv_data = result_df.to_csv(index=False).encode("utf-8-sig")
st.download_button(
    "分析結果をCSVで保存",
    data=csv_data,
    file_name="audio_quality_analysis.csv",
    mime="text/csv",
)

# -----------------------------
# 個別分析
# -----------------------------
st.subheader("個別音声の確認")

selected_name = st.selectbox(
    "確認する音声を選択",
    options=result_df["ファイル名"].tolist(),
)

selected_row = result_df[result_df["ファイル名"] == selected_name].iloc[0]
selected_audio = audio_map[selected_name]

if selected_row["判定"] == "使用推奨":
    st.markdown(
        f'<div class="quality-good">判定：{selected_row["判定"]}</div>',
        unsafe_allow_html=True,
    )
elif selected_row["判定"] == "要確認":
    st.markdown(
        f'<div class="quality-warn">判定：{selected_row["判定"]}</div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        f'<div class="quality-bad">判定：{selected_row["判定"]}</div>',
        unsafe_allow_html=True,
    )

st.write(f'**主な問題：** {selected_row["主な問題"]}')
st.audio(selected_audio.y, sample_rate=selected_audio.sr)

left, right = st.columns(2)

with left:
    st.pyplot(plot_waveform(selected_audio), use_container_width=True)

with right:
    st.pyplot(plot_spectrogram(selected_audio), use_container_width=True)

st.markdown("#### 特徴量")
feature_table = pd.DataFrame(
    {
        "項目": [
            "長さ",
            "サンプリングレート",
            "平均音量",
            "最大音量",
            "無音率",
            "ノイズスコア",
            "基本周波数",
            "ゼロ交差率",
            "スペクトル重心",
            "帯域幅",
            "ロールオフ",
            "クリッピング率",
            "AI異常度",
        ],
        "値": [
            f'{selected_row["長さ(秒)"]} 秒',
            f'{selected_row["サンプリングレート"]} Hz',
            f'{selected_row["平均音量(dBFS)"]} dBFS',
            f'{selected_row["最大音量(dBFS)"]} dBFS',
            f'{selected_row["無音率"]:.2%}',
            selected_row["ノイズスコア"],
            (
                f'{selected_row["基本周波数(Hz)"]} Hz'
                if pd.notna(selected_row["基本周波数(Hz)"])
                else "推定できませんでした"
            ),
            selected_row["ゼロ交差率"],
            f'{selected_row["スペクトル重心(Hz)"]} Hz',
            f'{selected_row["帯域幅(Hz)"]} Hz',
            f'{selected_row["ロールオフ(Hz)"]} Hz',
            f'{selected_row["クリッピング率"]:.2%}',
            selected_row["AI異常度"],
        ],
    }
)

st.dataframe(feature_table, use_container_width=True, hide_index=True)
