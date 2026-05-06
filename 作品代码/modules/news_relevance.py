"""
个股与国际政治/政策新闻的相关性（可解释规则，非摘抄全文）。

思路：
1. 从新闻标题/摘要中识别「国际政策主题」（关税/美联储/地缘等）。
2. 用 A 股常见行业归类，给出「该行业对哪类国际主题更敏感」的权重矩阵。
3. 相关性 = 主题命中强度 × 行业敏感度，再辅以公司简称命中加成。
4. 仅当相关性超过阈值时，认为该条新闻可能对股价有传导意义（用于展示与风险加权）。
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

# ---------- 国际政治/政策主题（关键词 → 主题）----------
INTL_THEMES: Dict[str, List[str]] = {
    "中美贸易与科技管制": [
        "关税",
        "中美",
        "脱钩",
        "实体清单",
        "出口管制",
        "对华",
        "贸易战",
        "芯片法案",
        "技术封锁",
        "制裁中企",
    ],
    "美联储与全球流动性": [
        "美联储",
        "联储",
        "加息",
        "降息",
        "联邦基金",
        "鲍威尔",
        "FOMC",
        "缩表",
        "量化宽松",
        "美元",
        "美债",
    ],
    "地缘冲突与制裁": [
        "战争",
        "俄乌",
        "中东",
        "台海",
        "制裁",
        "冲突",
        "地缘",
        "禁运",
        "紧张",
        "军演",
    ],
    "能源与大宗商品": ["原油", "OPEC", "油价", "天然气", "大宗", "铜价", "金价", "煤炭出口"],
    "欧盟与其他经济体": ["欧盟", "欧洲", "英国", "日本", "印度"],
}

# 行业关键词 → 内部簇名（与东财「所属行业」常见写法模糊匹配）
_INDUSTRY_CLUSTER_PATTERNS: List[Tuple[str, str]] = [
    (r"半导体|芯片|集成电路|电子元件", "科技出口链"),
    (r"计算机|软件|通信|互联网|传媒", "科技内需与出海"),
    (r"汽车|新能源|电池|锂电|光伏|风电", "新能源与汽车"),
    (r"机械|家电|纺织|轻工|贸易", "出口制造"),
    (r"银行|保险|证券|金融|多元金融", "金融"),
    (r"军工|航天|船舶|航空装备", "军工国防"),
    (r"石油|化工|有色|煤炭|钢铁|矿业|能源", "能源资源"),
    (r"农业|食品|养殖|种植", "农业消费"),
    (r"医药|生物", "医药"),
    (r"房地产|建筑|建材", "地产链"),
]


def classify_industry_cluster(industry: str) -> str:
    s = (industry or "").strip()
    if not s:
        return "综合"
    for pat, name in _INDUSTRY_CLUSTER_PATTERNS:
        if re.search(pat, s):
            return name
    return "综合"

# 行业簇 × 主题：对该股「国际新闻→股价」传导的相对敏感度 0~1
_INDUSTRY_THEME_SENS: Dict[str, Dict[str, float]] = {
    "科技出口链": {
        "中美贸易与科技管制": 0.98,
        "地缘冲突与制裁": 0.75,
        "美联储与全球流动性": 0.55,
        "能源与大宗商品": 0.25,
        "欧盟与其他经济体": 0.45,
    },
    "科技内需与出海": {
        "中美贸易与科技管制": 0.65,
        "地缘冲突与制裁": 0.45,
        "美联储与全球流动性": 0.60,
        "能源与大宗商品": 0.20,
        "欧盟与其他经济体": 0.40,
    },
    "新能源与汽车": {
        "中美贸易与科技管制": 0.70,
        "地缘冲突与制裁": 0.50,
        "美联储与全球流动性": 0.65,
        "能源与大宗商品": 0.55,
        "欧盟与其他经济体": 0.55,
    },
    "出口制造": {
        "中美贸易与科技管制": 0.85,
        "地缘冲突与制裁": 0.60,
        "美联储与全球流动性": 0.50,
        "能源与大宗商品": 0.45,
        "欧盟与其他经济体": 0.50,
    },
    "金融": {
        "中美贸易与科技管制": 0.35,
        "地缘冲突与制裁": 0.40,
        "美联储与全球流动性": 0.95,
        "能源与大宗商品": 0.30,
        "欧盟与其他经济体": 0.35,
    },
    "军工国防": {
        "中美贸易与科技管制": 0.45,
        "地缘冲突与制裁": 0.95,
        "美联储与全球流动性": 0.35,
        "能源与大宗商品": 0.40,
        "欧盟与其他经济体": 0.30,
    },
    "能源资源": {
        "中美贸易与科技管制": 0.40,
        "地缘冲突与制裁": 0.85,
        "美联储与全球流动性": 0.55,
        "能源与大宗商品": 0.90,
        "欧盟与其他经济体": 0.40,
    },
    "农业消费": {
        "中美贸易与科技管制": 0.50,
        "地缘冲突与制裁": 0.55,
        "美联储与全球流动性": 0.40,
        "能源与大宗商品": 0.50,
        "欧盟与其他经济体": 0.35,
    },
    "医药": {
        "中美贸易与科技管制": 0.55,
        "地缘冲突与制裁": 0.40,
        "美联储与全球流动性": 0.55,
        "能源与大宗商品": 0.25,
        "欧盟与其他经济体": 0.45,
    },
    "地产链": {
        "中美贸易与科技管制": 0.30,
        "地缘冲突与制裁": 0.35,
        "美联储与全球流动性": 0.75,
        "能源与大宗商品": 0.35,
        "欧盟与其他经济体": 0.30,
    },
    "综合": {
        "中美贸易与科技管制": 0.55,
        "地缘冲突与制裁": 0.55,
        "美联储与全球流动性": 0.60,
        "能源与大宗商品": 0.45,
        "欧盟与其他经济体": 0.45,
    },
}


def _theme_hits(text: str) -> Dict[str, int]:
    t = str(text or "")
    out: Dict[str, int] = {}
    for theme, kws in INTL_THEMES.items():
        cnt = sum(1 for k in kws if k in t)
        if cnt:
            out[theme] = cnt
    return out


def international_policy_relevance(
    title: str,
    summary: str,
    industry: str,
    stock_name: str = "",
) -> Tuple[float, List[str], str]:
    """
    返回 (0~1 相关性, 命中的主题列表, 一句传导说明)。
    """
    text = f"{title} {summary}".strip()
    if not text:
        return 0.0, [], "无文本"

    cluster = classify_industry_cluster(industry)
    sens = _INDUSTRY_THEME_SENS.get(cluster, _INDUSTRY_THEME_SENS["综合"])

    hits = _theme_hits(text)
    if not hits:
        return 0.0, [], "未识别国际政治/政策类主题"

    best_score = 0.0
    best_themes: List[str] = []
    for theme, cnt in hits.items():
        base = float(sens.get(theme, 0.35))
        # 多关键词略增强，上限压缩
        strength = min(1.0, 0.35 + 0.22 * min(cnt, 4))
        score = base * strength
        if score > best_score:
            best_score = score
            best_themes = [theme]
        elif abs(score - best_score) < 1e-6 and theme not in best_themes:
            best_themes.append(theme)

    # 公司简称出现在国际新闻中：直接经营或海外敞口线索
    name_bonus = 0.0
    sn = (stock_name or "").strip().replace(" ", "")
    if len(sn) >= 2 and sn in text:
        name_bonus = 0.12

    rel = min(1.0, best_score + name_bonus)

    reason_parts = [
        f"行业簇「{cluster}」",
        f"命中主题：{', '.join(best_themes) if best_themes else '—'}",
    ]
    if name_bonus:
        reason_parts.append("标题/摘要含公司简称（经营或海外敞口线索）")
    explain = "；".join(reason_parts) + f"。主题-行业敏感度最高约 {best_score:.2f}。"

    return rel, best_themes, explain


def filter_global_news_for_stock(
    global_rows: List[Dict[str, Any]],
    industry: str,
    stock_name: str,
    min_relevance: float = 0.12,
    limit: int = 25,
) -> List[Dict[str, Any]]:
    """
    仅保留「国际政治/政策相关性」达阈值的全球快讯，按相关性降序。
    每条附带 relevance、intl_themes、impact_reason。
    """
    scored: List[Dict[str, Any]] = []
    for it in global_rows or []:
        title = str(it.get("title", "") or "")
        summ = str(it.get("summary", "") or "")
        rel, themes, reason = international_policy_relevance(title, summ, industry, stock_name)
        if rel < min_relevance:
            continue
        row = dict(it)
        row["intl_relevance"] = round(rel, 4)
        row["intl_themes"] = themes
        row["impact_reason"] = reason
        scored.append(row)

    scored.sort(key=lambda x: float(x.get("intl_relevance", 0)), reverse=True)
    return scored[:limit]


def weighted_keyword_risk_from_texts(
    texts_with_weight: List[Tuple[str, float]],
    kw_map: Dict[str, float],
    base: float = 40.0,
    cap_extra: float = 60.0,
) -> Tuple[float, float, List[Dict[str, Any]]]:
    """
    关键词风险层，但每条文本乘相关性权重后再累加。
    """
    from risk_engine_v2 import clamp  # 局部导入避免循环

    total_w = 0.0
    events: List[Dict[str, Any]] = []
    for text, rel_w in texts_with_weight:
        s = str(text or "")
        if not s.strip() or rel_w <= 0:
            continue
        for kw, w in kw_map.items():
            if kw in s:
                contrib = w * rel_w
                total_w += contrib
                events.append({"text": s[:180], "keyword": kw, "weight": w, "rel_weight": rel_w, "contrib": contrib})
    r = clamp(base + min(total_w, cap_extra))
    return r, total_w, events[:24]


def build_weighted_global_texts(
    global_rows: List[Dict[str, Any]],
    industry: str,
    stock_name: str,
    min_relevance: float = 0.08,
) -> List[Tuple[str, float]]:
    """
    将全球快讯拆成 (标题+摘要, 相关性) ；低于阈值的文本权重为 0（不参与环境风险累加）。
    """
    out: List[Tuple[str, float]] = []
    for it in global_rows or []:
        title = str(it.get("title", "") or "")
        summ = str(it.get("summary", "") or "")
        rel, _, _ = international_policy_relevance(title, summ, industry, stock_name)
        w = rel if rel >= min_relevance else 0.0
        out.append((f"{title} {summ}".strip(), w))
    return out


def build_weighted_calendar_texts(
    calendar_df,
    industry: str,
) -> List[Tuple[str, float]]:
    """
    财经日历每行：地区+事件 与行业/国际主题交叉，得到相关性权重。
    """
    import pandas as pd

    if calendar_df is None or calendar_df.empty:
        return []
    df = calendar_df.copy()
    cluster = classify_industry_cluster(industry)
    sens = _INDUSTRY_THEME_SENS.get(cluster, _INDUSTRY_THEME_SENS["综合"])
    rows: List[Tuple[str, float]] = []

    for _, row in df.head(120).iterrows():
        region = str(row.get("地区", "") or "")
        ev = str(row.get("事件", "") or "")
        line = f"{region} {ev}".strip()
        if not line:
            continue
        hits = _theme_hits(line)
        if not hits:
            # 日历里常见「美国CPI」等：用地区+美元利率类弱匹配
            rel = 0.0
            if "美国" in region or "美" in region:
                if any(x in ev for x in ("联储", "非农", "CPI", "PPI", "利率", "GDP")):
                    rel = sens.get("美联储与全球流动性", 0.5) * 0.55
            if "中国" in region or "中" in region:
                if any(x in ev for x in ("LPR", "降准", "央行", "PMI", "CPI")):
                    rel = max(rel, sens.get("美联储与全球流动性", 0.4) * 0.45)
            w = rel
        else:
            best = 0.0
            for th in hits:
                best = max(best, float(sens.get(th, 0.35)))
            w = min(1.0, best * (0.4 + 0.15 * min(sum(hits.values()), 5)))
        if w > 0.05:
            rows.append((line, w))
    return rows


def stock_texts_for_intl_geo_macro(
    stock_news: List[Dict[str, Any]],
    industry: str,
    stock_name: str,
    min_relevance: float = 0.12,
) -> List[Tuple[str, float]]:
    """
    仅将「含国际政治/政策主题且与该股行业传导相关」的个股新闻，纳入地缘/宏观关键词池。
    """
    out: List[Tuple[str, float]] = []
    for it in stock_news or []:
        title = str(it.get("title", "") or "")
        if not title:
            continue
        rel, _, _ = international_policy_relevance(title, "", industry, stock_name)
        if rel >= min_relevance:
            out.append((title, rel))
    return out
