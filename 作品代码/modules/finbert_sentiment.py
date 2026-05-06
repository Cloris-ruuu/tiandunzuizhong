"""
财经文本情感（FinBERT）：与作品介绍书中「文本情绪分析（FinBERT）」一致。
输出约 [-1, 1] 的得分：偏正面为高、偏负面为低。

需安装：pip install transformers torch
首次运行会下载 yiyanghkust/finbert-tone（默认经 hf-mirror，国内更易成功）。

环境变量：
- 已设置 HF_ENDPOINT：完全尊重用户配置。
- TIANDUN_OFFICIAL_HF=1：强制使用官方 https://huggingface.co（境外网络）。
- 未设置 HF_ENDPOINT 且未设 TIANDUN_OFFICIAL_HF：默认 HF_ENDPOINT=https://hf-mirror.com
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

FINBERT_MODEL_ID = "yiyanghkust/finbert-tone"
HF_HOME = os.environ.get("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))

# 单次失败即短路，避免每条新闻都触发 Hugging Face 多次重试
_finbert_bundle: Optional[Tuple[Any, Any, Any]] = None
_finbert_load_error: Optional[str] = None


def _ensure_hf_endpoint() -> None:
    """国内常无法直连 huggingface.co，默认走镜像；需官方源时设置 TIANDUN_OFFICIAL_HF=1 或自行 export HF_ENDPOINT。"""
    if os.environ.get("HF_ENDPOINT"):
        return
    if os.environ.get("TIANDUN_OFFICIAL_HF", "").lower() in ("1", "true", "yes"):
        os.environ["HF_ENDPOINT"] = "https://huggingface.co"
        return
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


def _load_finbert() -> Tuple[Any, Any, Any]:
    global _finbert_bundle, _finbert_load_error
    if _finbert_load_error is not None:
        raise RuntimeError(_finbert_load_error)
    if _finbert_bundle is not None:
        return _finbert_bundle

    _ensure_hf_endpoint()
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            FINBERT_MODEL_ID,
            cache_dir=HF_HOME,
        )
        mdl = AutoModelForSequenceClassification.from_pretrained(
            FINBERT_MODEL_ID,
            cache_dir=HF_HOME,
        )
        mdl.eval()
        _finbert_bundle = (tok, mdl, torch)
        return _finbert_bundle
    except Exception as e:
        _finbert_load_error = str(e)
        raise RuntimeError(_finbert_load_error) from e


def finbert_score_text(text: str) -> Tuple[float, Dict[str, float]]:
    """
    单条文本 FinBERT 情感得分，范围约 [-1, 1]。
    失败时返回 (0.0, {})。
    """
    if not text or not str(text).strip():
        return 0.0, {}
    try:
        tok, mdl, torch = _load_finbert()
        inputs = tok(
            str(text)[:512],
            return_tensors="pt",
            truncation=True,
            padding=True,
        )
        with torch.no_grad():
            logits = mdl(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        id2label = mdl.config.id2label
        prob_map: Dict[str, float] = {}
        for i in range(len(probs)):
            lab = str(id2label[i]).lower()
            prob_map[lab] = float(probs[i])
        pos = prob_map.get("positive", prob_map.get("pos", 0.0))
        neg = prob_map.get("negative", prob_map.get("neg", 0.0))
        score = float(np.clip(pos - neg, -1.0, 1.0))
        return score, prob_map
    except Exception:
        return 0.0, {}


def compute_finbert_daily_curve(
    news_items: List[dict],
    max_titles: int = 50,
) -> Tuple[pd.DataFrame, Optional[float], str]:
    """
    对近期新闻标题按日聚合 FinBERT 平均得分，用于「新闻情感曲线」。

    返回: (日频 DataFrame[date, finbert_score], 全样本均值, 说明文案)
    """
    _ensure_hf_endpoint()
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    try:
        import transformers  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return (
            pd.DataFrame(columns=["date", "finbert_score"]),
            None,
            "未安装 transformers / torch，无法使用 FinBERT 曲线。可执行：pip install transformers torch",
        )

    if not news_items:
        return pd.DataFrame(columns=["date", "finbert_score"]), None, "无新闻标题"

    try:
        _load_finbert()
    except Exception as e:
        msg = (
            f"FinBERT 模型下载或加载失败：{e}。"
            " 若仍超时：可换网络/代理，或手动设置镜像后重启：export HF_ENDPOINT=https://hf-mirror.com；"
            "已下载过模型时可检查 HF_HOME 缓存目录。"
            " 不需要该曲线时可：export TIANDUN_DISABLE_FINBERT=1 后启动 Streamlit。"
        )
        return pd.DataFrame(columns=["date", "finbert_score"]), None, msg

    rows = []
    for it in news_items[:max_titles]:
        title = str(it.get("title", "") or "").strip()
        dt = it.get("date", None)
        if not title or dt is None:
            continue
        score, _ = finbert_score_text(title)
        rows.append({"date": pd.to_datetime(dt).normalize(), "finbert": score})

    if not rows:
        return pd.DataFrame(columns=["date", "finbert_score"]), None, "无有效标题日期"

    df = pd.DataFrame(rows)
    daily = df.groupby("date", as_index=False)["finbert"].mean()
    daily = daily.rename(columns={"finbert": "finbert_score"}).sort_values("date")
    mean_all = float(df["finbert"].mean())
    note = f"已对最多 {max_titles} 条标题逐条打分后按日平均（FinBERT）。"
    return daily.reset_index(drop=True), mean_all, note
