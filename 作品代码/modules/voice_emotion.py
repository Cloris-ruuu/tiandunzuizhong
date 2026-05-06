"""
中文电话会录音：语音转写 + 声学情绪 + 文本情感 + 综合判定。

依赖安装（建议在虚拟环境中）::

    pip install openai-whisper torch torchaudio transformers librosa soundfile joblib scikit-learn numpy

首次运行会从网络下载 Whisper、HuggingFace 模型；若失败请检查代理或设置环境变量::

    export HF_HOME=~/.cache/huggingface
    export TRANSFORMERS_CACHE=~/.cache/huggingface

声学情绪说明：
- 优先尝试 HuggingFace 上基于 wav2vec2 的英文情绪模型（对中文语音的泛化有限，仅作参考）。
- 若失败或未安装相关库，则尝试加载本地 MFCC + joblib 分类器（见 models/acoustic_emotion_mfcc.joblib）。
- 若仍不可用，返回「中性」并降低置信度，并在返回字典的 notes 中说明。

文本情感：使用 FinBERT（英文财经语境训练），对中文转写结果仅供参考。
"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# 缓存目录
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
WHISPER_CACHE = os.environ.get("WHISPER_CACHE", str(Path.home() / ".cache" / "whisper"))
HF_HOME = os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
os.environ.setdefault("HF_HOME", HF_HOME)
os.environ.setdefault("TRANSFORMERS_OFFLINE", "0")

# 本地 MFCC 分类器（需自行训练后放置）
DEFAULT_MFCC_JOBLIB = DEFAULT_MODELS_DIR / "acoustic_emotion_mfcc.joblib"

# HuggingFace 声学模型（英文情绪，标签需映射到中文业务标签）
HF_ACOUSTIC_MODEL = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"

# 文本情感模型
FINBERT_MODEL = "yiyanghkust/finbert-tone"

# 英文情绪标签 -> 紧张/自信/回避/中性
_EN_TO_CN: Dict[str, str] = {
    "angry": "紧张",
    "disgust": "紧张",
    "fearful": "紧张",
    "fear": "紧张",
    "happy": "自信",
    "calm": "自信",
    "neutral": "中性",
    "sad": "回避",
    "surprised": "中性",
    "ps": "中性",  # 部分版本标签缩写
}


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _transcribe_whisper(file_path: str, model_size: str = "base") -> Tuple[str, str]:
    """Whisper 转写，优先中文。返回 (文本, 使用的模型名)。"""
    import whisper

    _ensure_dir(Path(WHISPER_CACHE))
    last_err: Optional[Exception] = None
    for size in (model_size, "base", "small", "tiny"):
        try:
            model = whisper.load_model(size, download_root=WHISPER_CACHE)
            result = model.transcribe(
                file_path,
                language="zh",
                task="transcribe",
                fp16=False,
            )
            text = (result.get("text") or "").strip()
            return text, size
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"Whisper 加载或转写失败: {last_err}")


def extract_mfcc_feature_vector(file_path: str, sr: int = 16000) -> np.ndarray:
    """librosa 提取 MFCC，拼接时间维上的均值、标准差、最大值（39 维）。"""
    import librosa

    y, orig_sr = librosa.load(file_path, sr=sr, mono=True)
    if y.size == 0:
        return np.zeros(39, dtype=np.float32)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    parts = [np.mean(mfcc, axis=1), np.std(mfcc, axis=1), np.max(mfcc, axis=1)]
    return np.hstack(parts).astype(np.float32)


def _predict_acoustic_hf(file_path: str) -> Optional[Tuple[str, float, str]]:
    """HuggingFace 音频分类管线。成功返回 (中文标签, 置信度, 原始英文标签)。"""
    try:
        import torch
        from transformers import pipeline

        device = 0 if torch.cuda.is_available() else -1
        pipe = pipeline(
            "audio-classification",
            model=HF_ACOUSTIC_MODEL,
            device=device,
        )
        out = pipe(file_path)
        if not out:
            return None
        top = out[0]
        label_en = str(top.get("label", "")).lower().strip()
        score = float(top.get("score", 0.0))
        # 去掉可能的前缀
        for sep in ", ":
            if sep in label_en:
                label_en = label_en.split(sep)[0].strip()
        cn = _EN_TO_CN.get(label_en, _EN_TO_CN.get(label_en.split("_")[-1], "中性"))
        return cn, score, label_en
    except Exception:
        return None


def _predict_acoustic_joblib(file_path: str) -> Optional[Tuple[str, float, str]]:
    """
    加载 joblib 对象，支持以下格式之一：
    - sklearn Pipeline（含 StandardScaler + Classifier），classes_ 顺序与训练一致
    - dict: {"pipeline": pipe, "labels": ["紧张","自信","回避","中性"]}
    """
    try:
        import joblib

        path = Path(os.environ.get("VOICE_MFCC_MODEL", str(DEFAULT_MFCC_JOBLIB)))
        if not path.is_file():
            return None
        obj: Any = joblib.load(path)
        x = extract_mfcc_feature_vector(file_path).reshape(1, -1)
        labels: List[str] = ["紧张", "自信", "回避", "中性"]

        if isinstance(obj, dict):
            pipe = obj.get("pipeline") or obj.get("model")
            labels = list(obj.get("labels", labels))
        else:
            pipe = obj

        proba = None
        if hasattr(pipe, "predict_proba"):
            proba = pipe.predict_proba(x)[0]
        elif hasattr(pipe, "decision_function"):
            raw = np.asarray(pipe.decision_function(x), dtype=float)
            if raw.ndim == 1:
                raw = raw.reshape(1, -1)
            raw = raw[0]
            exp = np.exp(raw - np.max(raw))
            proba = exp / (exp.sum() + 1e-12)
        if proba is None:
            idx = int(pipe.predict(x)[0])
            lab = labels[idx] if idx < len(labels) else "中性"
            return lab, 0.6, "joblib_predict"

        idx = int(np.argmax(proba))
        lab = labels[idx] if idx < len(labels) else "中性"
        return lab, float(proba[idx]), "joblib_proba"
    except Exception:
        return None


def _predict_acoustic_fallback() -> Tuple[str, float, str]:
    return "中性", 0.35, "fallback"


def _finbert_score(text: str) -> Tuple[float, Dict[str, float]]:
    """
    FinBERT 三分类：positive / negative / neutral -> 得分约 [-1, 1]。
    得分 = P(pos) - P(neg)，再裁剪到 [-1, 1]。
    """
    if not text or not text.strip():
        return 0.0, {}

    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(FINBERT_MODEL, cache_dir=HF_HOME)
        mdl = AutoModelForSequenceClassification.from_pretrained(FINBERT_MODEL, cache_dir=HF_HOME)
        mdl.eval()
        inputs = tok(
            text[:512],
            return_tensors="pt",
            truncation=True,
            padding=True,
        )
        with torch.no_grad():
            logits = mdl(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        id2label = mdl.config.id2label
        prob_map = {str(id2label[i]).lower(): float(probs[i]) for i in range(len(probs))}
        pos = prob_map.get("positive", prob_map.get("pos", 0.0))
        neg = prob_map.get("negative", prob_map.get("neg", 0.0))
        score = float(np.clip(pos - neg, -1.0, 1.0))
        return score, prob_map
    except Exception:
        return 0.0, {}


def _fuse_emotion(acoustic_label: str, text_score: float) -> str:
    """
    融合规则（按需求）：
    - 若声学为「紧张」或「回避」，且文本情感得分 < -0.5，则综合为「高风险」；
    - 否则为「中性」。

    说明：仅两种综合档位；若需扩展「低风险」等，可在此函数中追加条件。
    """
    if acoustic_label in ("紧张", "回避") and text_score < -0.5:
        return "高风险"
    return "中性"


def analyze_audio(file_path: str, whisper_model: str = "base") -> Dict[str, Any]:
    """
    分析单条音频（.wav / .mp3，中文电话会场景）。

    返回字典字段：
        text, acoustic_emotion, acoustic_confidence, text_sentiment,
        combined_emotion, notes (可选说明), details (中间信息)
    """
    path = Path(file_path)
    out: Dict[str, Any] = {
        "text": "",
        "acoustic_emotion": "中性",
        "acoustic_confidence": 0.0,
        "text_sentiment": 0.0,
        "combined_emotion": "中性",
        "notes": "",
        "details": {},
    }

    if not path.is_file():
        out["notes"] = f"文件不存在: {file_path}"
        print("[voice_emotion]", out["notes"])
        return out

    suffix = path.suffix.lower()
    if suffix not in (".wav", ".mp3", ".m4a", ".flac"):
        out["notes"] = f"不支持的扩展名: {suffix}（推荐 .wav 或 .mp3）"
        print("[voice_emotion]", out["notes"])
        return out

    details: Dict[str, Any] = {}

    # 1) Whisper
    try:
        text, used_whisper = _transcribe_whisper(str(path), model_size=whisper_model)
        out["text"] = text
        details["whisper_model"] = used_whisper
        print(f"[voice_emotion] Whisper ({used_whisper}) 转写: {text[:200]}{'...' if len(text) > 200 else ''}")
    except Exception as e:
        out["notes"] = f"语音转写失败: {e}"
        details["whisper_error"] = traceback.format_exc()
        print("[voice_emotion]", out["notes"])
        out["details"] = details
        return out

    # 2) 声学情绪
    ac = _predict_acoustic_hf(str(path))
    ac_source = "huggingface_wav2vec2"
    if ac is None:
        ac = _predict_acoustic_joblib(str(path))
        ac_source = "joblib_mfcc"
    if ac is None:
        ac = _predict_acoustic_fallback()
        ac_source = "fallback"
        out["notes"] = (
            "声学模型未就绪：HF 管线失败且未找到本地 MFCC 分类器 "
            f"({DEFAULT_MFCC_JOBLIB})。已使用中性占位。"
        )

    out["acoustic_emotion"], out["acoustic_confidence"], raw_lbl = ac
    details["acoustic_source"] = ac_source
    details["acoustic_raw_label"] = raw_lbl
    print(
        f"[voice_emotion] 声学情绪: {out['acoustic_emotion']} "
        f"(置信度 {out['acoustic_confidence']:.3f}, 来源 {ac_source}, 原始 {raw_lbl})"
    )

    # 3) 文本情感
    ts, prob_map = _finbert_score(out["text"])
    out["text_sentiment"] = ts
    details["finbert_probs"] = prob_map
    print(f"[voice_emotion] 文本情感得分: {ts:.3f}  (FinBERT 概率: {prob_map})")

    # 4) 融合
    out["combined_emotion"] = _fuse_emotion(out["acoustic_emotion"], out["text_sentiment"])
    print(f"[voice_emotion] 综合情绪: {out['combined_emotion']}")

    out["details"] = details
    return out


def example_cli() -> None:
    if len(sys.argv) < 2:
        print("用法: python -m modules.voice_emotion <音频路径>")
        print("示例: python -m modules.voice_emotion ./samples/call.wav")
        return
    result = analyze_audio(sys.argv[1])
    print("\n========== 最终结果 ==========")
    for k, v in result.items():
        if k != "details":
            print(f"  {k}: {v}")
    if result.get("details"):
        print("  details:", result["details"])


if __name__ == "__main__":
    example_cli()
