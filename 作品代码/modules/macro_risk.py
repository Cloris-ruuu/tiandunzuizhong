"""
宏观 / 地缘 / 公司层面环境风险。

地缘与宏观层：仅对「国际政治/政策主题 × 行业传导」相关的文本加权，
避免把与该股无关的国际花边新闻等同计入风险（见 news_relevance）。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from .news_relevance import (
    build_weighted_calendar_texts,
    build_weighted_global_texts,
    classify_industry_cluster,
    filter_global_news_for_stock,
    stock_texts_for_intl_geo_macro,
    weighted_keyword_risk_from_texts,
)
from risk_engine_v2 import clamp


# 公司层面：经营、合规、资金面压力（偏个股新闻，默认与本公司直接相关）
COMPANY_STRESS_KW: Dict[str, float] = {
    "退市": 14,
    "ST": 10,
    "立案": 12,
    "调查": 9,
    "问询": 8,
    "警示": 7,
    "减持": 8,
    "质押": 8,
    "违约": 13,
    "债务": 7,
    "巨亏": 11,
    "亏损": 6,
    "变脸": 10,
    "资不抵债": 14,
    "破产": 13,
    "冻结": 8,
    "查封": 8,
    "诉讼": 7,
    "处罚": 9,
    "造假": 12,
    "财务": 4,
    "业绩": 4,
}

GEOPOLITICAL_KW: Dict[str, float] = {
    "战争": 14,
    "冲突": 11,
    "制裁": 10,
    "地缘": 8,
    "关税": 9,
    "台海": 11,
    "俄乌": 10,
    "中东": 8,
    "美军": 7,
    "紧张": 6,
    "封锁": 9,
    "禁运": 9,
    "外交": 5,
    "核": 8,
    "军演": 7,
    "停火": 4,
}

MACRO_POLICY_KW: Dict[str, float] = {
    "美联储": 10,
    "联储": 8,
    "加息": 11,
    "降息": 9,
    "利率": 6,
    "联邦基金": 10,
    "LPR": 8,
    "逆回购": 6,
    "降准": 9,
    "央行": 7,
    "货币政策": 8,
    "非农": 7,
    "CPI": 6,
    "PPI": 5,
    "PCE": 6,
    "缩表": 9,
    "量化宽松": 7,
    "债务上限": 9,
    "财政": 5,
    "通胀": 6,
    "衰退": 8,
}


def _keyword_layer_risk(texts: List[str], kw_map: Dict[str, float], base: float = 40.0) -> tuple:
    """无权重：用于公司层（个股新闻默认可直接作用于该公司）。"""
    total_w = 0.0
    events: List[Dict[str, Any]] = []
    for t in texts:
        s = str(t or "")
        if not s.strip():
            continue
        for kw, w in kw_map.items():
            if kw in s:
                total_w += w
                events.append({"text": s[:200], "keyword": kw, "weight": w})
    r = clamp(base + min(total_w, 60.0))
    return r, total_w, events[:20]


def score_environment_bundle(
    stock_news_items: List[Dict[str, Any]],
    global_headline_rows: List[Dict[str, Any]],
    calendar_df: Optional[pd.DataFrame] = None,
    industry: str = "",
    stock_name: str = "",
) -> Dict[str, Any]:
    """
    返回三维风险（0~100）及合成 environment_risk。
    地缘/宏观：仅使用与 (industry, stock_name) 国际政策传导相关的文本加权。
    """
    stock_titles = [str(it.get("title", "")) for it in (stock_news_items or [])]

    cluster = classify_industry_cluster(industry)

    company_risk, cw, c_ev = _keyword_layer_risk(stock_titles, COMPANY_STRESS_KW)

    # 全球快讯 + 日历 + 个股中国际主题新闻 → 加权文本
    wg = build_weighted_global_texts(global_headline_rows or [], industry, stock_name, min_relevance=0.08)
    wcal = build_weighted_calendar_texts(calendar_df, industry)
    wstock_intl = stock_texts_for_intl_geo_macro(stock_news_items or [], industry, stock_name, min_relevance=0.12)

    texts_geo: List[tuple] = [(t, w) for t, w in wg if w > 0] + [(t, w) for t, w in wstock_intl]
    texts_macro: List[tuple] = [(t, w) for t, w in wg if w > 0] + [(t, w) for t, w in wcal] + [(t, w) for t, w in wstock_intl]

    geo_risk, gw, g_ev = weighted_keyword_risk_from_texts(texts_geo, GEOPOLITICAL_KW)
    macro_risk, mw, m_ev = weighted_keyword_risk_from_texts(texts_macro, MACRO_POLICY_KW)

    env_combined = clamp(0.30 * company_risk + 0.36 * geo_risk + 0.34 * macro_risk)

    # 仅展示：与该股行业传导相关的国际政治/政策快讯（高相关优先）
    related_intl = filter_global_news_for_stock(
        global_headline_rows or [],
        industry,
        stock_name,
        min_relevance=0.14,
        limit=20,
    )

    return {
        "company_stress_risk": float(company_risk),
        "social_geopolitical_risk": float(geo_risk),
        "macro_policy_risk": float(macro_risk),
        "environment_risk": float(env_combined),
        "weight_company": float(cw),
        "weight_geo": float(gw),
        "weight_macro": float(mw),
        "hits_company": c_ev[:8],
        "hits_geo": g_ev[:8],
        "hits_macro": m_ev[:8],
        "industry_cluster": cluster,
        "related_intl_news": related_intl,
        "sources_note": "地缘/宏观层已按「国际主题×行业敏感度」过滤加权；公司层仍基于该股全部新闻标题。",
    }
