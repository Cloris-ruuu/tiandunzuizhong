"""天盾 · A股投资风控（面向投资者展示）"""

from __future__ import annotations

import os
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed, wait
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import plotly.io as pio
import streamlit as st

pio.templates.default = "plotly_dark"

from data_fetcher import TianDunDataFetcher, normalize_stock_code
from modules.macro_risk import score_environment_bundle
from modules.news_relevance import filter_global_news_for_stock
from risk_engine_v2 import (
    calculate_comprehensive_risk,
    calculate_daily_composite_risk_trend,
    calculate_esg_risk_combined,
    calculate_financial_risk,
    calculate_portfolio_metrics,
    calculate_quant_risk,
    calculate_sentiment_daily_risk,
    calculate_supply_chain_risk_simulated,
    score_level,
)


st.set_page_config(page_title="天盾·投资风控", layout="wide", initial_sidebar_state="expanded")

# 深色主题 + 顶栏气质（对齐 index.html 紫蓝渐变与卡片层次）
st.markdown(
    """
<style>
/* 不引用外网字体，避免国内网络拖慢首屏 */
html, body, [class*="css"] {
    font-family: ui-sans-serif, -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif !important;
}
.block-container { padding-top: 1.25rem !important; max-width: 1400px !important; }
.tiandun-hero {
    padding: 0.5rem 0 1rem 0;
    border-bottom: 1px solid rgba(255,255,255,0.08);
    margin-bottom: 1rem;
}
.tiandun-hero h1 {
    font-size: clamp(1.65rem, 3vw, 2.15rem);
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0 0 0.35rem 0;
    background: linear-gradient(135deg, #c084fc 0%, #60a5fa 55%, #38bdf8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.tiandun-hero p {
    margin: 0;
    color: #9ca3af;
    font-size: 0.98rem;
    line-height: 1.5;
}
div[data-testid="stDecoration"] { background-image: linear-gradient(90deg, #7c3aed, #2563eb) !important; }
[data-testid="stSidebar"] { border-right: 1px solid rgba(255,255,255,0.06) !important; }
div[data-testid="stExpander"] {
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 12px !important;
}
.stTabs [data-baseweb="tab-list"] { gap: 6px; background: rgba(255,255,255,0.04); padding: 6px; border-radius: 10px; }
.stTabs [aria-selected="true"] { background: linear-gradient(135deg, rgba(139,92,246,0.35), rgba(59,130,246,0.25)) !important; border-radius: 8px !important; }
div[data-testid="stHorizontalBlock"] > div[data-testid="column"],
div[data-testid="stMetricContainer"] { min-width: 0 !important; }
div[data-testid="stMetricValue"] {
    font-size: 1.05rem !important;
    line-height: 1.25 !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    word-break: break-word;
}
div[data-testid="stMetricLabel"] p {
    font-size: 0.78rem !important;
    line-height: 1.2 !important;
}
</style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def _get_fetcher() -> TianDunDataFetcher:
    # 略收紧超时，避免接口卡死时首屏长时间无响应（仍可在网络好时完整返回）
    return TianDunDataFetcher(request_timeout_s=7)


fetcher = _get_fetcher()

# TuShare：公网部署时在平台环境变量中设置 TIANDUN_TUSHARE_TOKEN（勿提交到 Git）
_tushare_tok = os.environ.get("TIANDUN_TUSHARE_TOKEN", os.environ.get("TUSHARE_TOKEN", "")).strip()
if _tushare_tok:
    fetcher.set_tushare_token(_tushare_tok)

# 默认展示：10 个热门板块 × 代表性股票（两行各 5 个按钮；首屏会并行拉取多只股票数据，略慢属正常）
DEFAULT_WATCHLIST: List[Dict[str, str]] = [
    {"code": "688981", "sector": "芯片制造"},
    {"code": "601318", "sector": "保险"},
    {"code": "300750", "sector": "新能源"},
    {"code": "600519", "sector": "白酒"},
    {"code": "600036", "sector": "银行"},
    {"code": "601012", "sector": "光伏"},
    {"code": "603259", "sector": "医药"},
    {"code": "601899", "sector": "有色金属"},
    {"code": "600900", "sector": "电力"},
    {"code": "002475", "sector": "消费电子"},
]


def _sync_tracked_to_holdings() -> None:
    """关注列表中的股票若尚无持仓记录，则按示例仓位占位（示例关注不计真实盈亏）。"""
    for c in st.session_state.tracked_codes:
        if c not in st.session_state.holdings:
            st.session_state.holdings[c] = {
                "shares": 100.0,
                "cost": 0.0,
                "name": "",
                "industry": "",
                "virtual": True,
            }


# -------------------- session 状态 --------------------
if "holdings" not in st.session_state:
    st.session_state.holdings = {}
if "tracked_codes" not in st.session_state:
    st.session_state.tracked_codes = [d["code"] for d in DEFAULT_WATCHLIST]
if "alerts" not in st.session_state:
    st.session_state.alerts = []
if "selected_stock" not in st.session_state:
    st.session_state.selected_stock = None

_sync_tracked_to_holdings()


def _seed_sentiment_daily(news_items: List[Dict]) -> pd.DataFrame:
    """
    由新闻标题计算“情绪得分”（关键词打分：基于真实标题数据，但情绪映射规则为合理模拟）。
    若标题为空，则返回空 DataFrame，app 层会做中性降级。
    """
    pos_kw = [
        "增长",
        "上涨",
        "利好",
        "突破",
        "盈利",
        "订单",
        "中标",
        "上调",
        "增持",
    ]
    neg_kw = [
        "风险",
        "下滑",
        "下跌",
        "亏损",
        "处罚",
        "违规",
        "诉讼",
        "减持",
        "暴雷",
        "停牌",
        "污染",
        "排放",
        "事故",
        "造假",
        "信披",
    ]

    if not news_items:
        return pd.DataFrame(columns=["date", "sentiment_score"])

    rows = []
    for it in news_items:
        title = str(it.get("title", "")).strip()
        dt = it.get("date", None)
        if not title or dt is None:
            continue
        pos_cnt = sum(1 for kw in pos_kw if kw in title)
        neg_cnt = sum(1 for kw in neg_kw if kw in title)
        denom = pos_cnt + neg_cnt + 1
        raw = (pos_cnt - neg_cnt) / denom  # 约略在 [-1,1]
        score = float(np.clip(raw, -1.0, 1.0))
        rows.append({"date": pd.to_datetime(dt), "sentiment_score": score})

    if not rows:
        return pd.DataFrame(columns=["date", "sentiment_score"])

    df = pd.DataFrame(rows).groupby("date", as_index=False)["sentiment_score"].mean()
    df = df.sort_values("date").reset_index(drop=True)
    return df


@st.cache_data(ttl=120, show_spinner=False)
def _load_spot_quotes() -> pd.DataFrame:
    df = fetcher.fetch_spot_quotes()
    return df if df is not None else pd.DataFrame()


@st.cache_data(ttl=600, show_spinner=False)
def _load_stock_ohlc(code: str, start_date: str, end_date: str) -> pd.DataFrame:
    return fetcher.fetch_stock_daily_ohlc(code, start_date=start_date, end_date=end_date, adjust="qfq")


@st.cache_data(ttl=300, show_spinner=False)
def _load_index_ohlc(start_date: str, end_date: str) -> pd.DataFrame:
    # 沪深300
    return fetcher.fetch_index_daily(index_symbol="000300", start_date=start_date, end_date=end_date)


@st.cache_data(ttl=1800, show_spinner=False)
def _load_financial_history(code: str) -> pd.DataFrame:
    return fetcher.fetch_financial_ratio_history(code, max_reports=12)


@st.cache_data(ttl=1800, show_spinner=False)
def _load_latest_financial_metrics(code: str) -> Dict:
    return fetcher.fetch_latest_financial_metrics(code)


@st.cache_data(ttl=21600, show_spinner=False)
def _load_esg_hz_table() -> pd.DataFrame:
    """华证 ESG 全市场表（新浪源），首次较慢，缓存约 6 小时。"""
    df = fetcher.fetch_esg_hz_sina_table()
    return df if df is not None else pd.DataFrame()


@st.cache_data(ttl=1800, show_spinner=False)
def _load_news_items(code: str, name: str, days: int = 30) -> List[Dict]:
    items = fetcher.fetch_stock_news_titles(code, name, days=days) or []
    out = []
    for it in items:
        out.append({"date": it.date, "title": it.title, "source": it.source})
    return out


@st.cache_data(ttl=300, show_spinner=False)
def _load_macro_context() -> Dict:
    """
    全球财经快讯 + 经济日历 + 美联储利率序列；三路并行并设总等待上限，避免串行拖慢首屏。
    """
    def _safe_global():
        try:
            return fetcher.fetch_global_finance_headlines_em(100) or []
        except Exception:
            return []

    def _safe_cal():
        try:
            return fetcher.fetch_economic_calendar_baidu()
        except Exception:
            return None

    def _safe_fed():
        try:
            return fetcher.fetch_us_fed_funds_rate_history()
        except Exception:
            return pd.DataFrame()

    with ThreadPoolExecutor(max_workers=3) as ex:
        f_g = ex.submit(_safe_global)
        f_c = ex.submit(_safe_cal)
        f_f = ex.submit(_safe_fed)
        done, not_done = wait({f_g, f_c, f_f}, timeout=14)
        for fut in not_done:
            fut.cancel()

    def _res(fut, default):
        if fut in done and fut.done():
            try:
                return fut.result()
            except Exception:
                return default
        return default

    return {
        "global": _res(f_g, []),
        "calendar": _res(f_c, None),
        "fed": _res(f_f, pd.DataFrame()),
    }


def _last_close_from_hist(hist: pd.DataFrame) -> Optional[float]:
    """日线最后一根收盘价，用于实时行情缺失时的市值与组合指标兜底。"""
    if hist is None or hist.empty or "close" not in hist.columns:
        return None
    s = pd.to_numeric(hist["close"], errors="coerce").dropna()
    if s.empty:
        return None
    return float(s.iloc[-1])


def _fetch_stock_io_bundle(
    code: str,
    spot_df: pd.DataFrame,
    start_date: str,
    end_date: str,
) -> tuple:
    """
    单只股票的纯 I/O 阶段（可并行）：日线、财务、新闻。
    不含 FinBERT 与风险合成，避免线程内加载大模型。
    """
    quote = fetcher.get_realtime_quote_from_spot(spot_df=spot_df, stock_code=code)
    hist = _load_stock_ohlc(code, start_date=start_date, end_date=end_date)
    if quote.get("price") is None:
        lc = _last_close_from_hist(hist)
        if lc is not None:
            quote = dict(quote)
            quote["price"] = lc
            quote["price_source"] = "ohlc_last_close"
    fin_hist = _load_financial_history(code)
    fin_latest = _load_latest_financial_metrics(code)
    news_items = _load_news_items(code, name=quote.get("name", code), days=30)
    return code, quote, hist, fin_hist, fin_latest, news_items


def _validate_add_holding(code_in: str, shares: float, cost: float) -> Optional[str]:
    code = normalize_stock_code(code_in)
    if not code:
        return "股票代码应为 6 位数字（沪深 A 股）。"
    if shares <= 0:
        return "持股数量必须大于 0。"
    if cost <= 0:
        return "成本价必须大于 0。"
    return None


def _get_stock_name_industry_from_spot(spot_df: pd.DataFrame, code: str) -> Dict:
    if spot_df is None or spot_df.empty:
        try:
            nm = fetcher.fetch_stock_name_from_eastmoney(code)
            return {"name": nm or code, "industry": ""}
        except Exception:
            return {"name": code, "industry": ""}

    code = normalize_stock_code(code)
    df = spot_df.copy()
    code_col_candidates = ["代码", "code", "股票代码", "Symbol", "sec_code", "证券代码"]
    name_col_candidates = ["名称", "name", "股票简称", "简称", "证券简称", "stock_name"]
    ind_col_candidates = ["所属行业", "industry", "行业"]

    def _first_present(cols):
        for c in cols:
            if c in df.columns:
                return c
        return None

    code_col = _first_present(code_col_candidates)
    name_col = _first_present(name_col_candidates)
    ind_col = _first_present(ind_col_candidates)

    if code_col is None:
        return {"name": code, "industry": ""}

    one = df.copy()
    one["_norm_code"] = one[code_col].apply(lambda x: normalize_stock_code(str(x).replace("sh", "").replace("sz", "")))
    one = one[one["_norm_code"] == code]
    if one.empty:
        return {"name": code, "industry": ""}
    one = one.iloc[0]
    name = code
    if name_col and name_col in one.index:
        v = one.get(name_col)
        name = str(v).strip() if v is not None else code

    industry = ""
    if ind_col and ind_col in one.index:
        v = one.get(ind_col)
        industry = str(v).strip() if v is not None else ""
    return {"name": name, "industry": industry}


def _resolve_stock_query(query: str, spot_df: pd.DataFrame) -> Optional[str]:
    """按 6 位代码或股票名称（模糊包含）解析为归一化代码。"""
    q = (query or "").strip()
    if not q:
        return None
    code_try = normalize_stock_code(q)
    if code_try:
        return code_try
    if spot_df is None or spot_df.empty:
        return None
    code_col_candidates = ["代码", "code", "股票代码", "Symbol", "sec_code", "证券代码"]
    name_col_candidates = ["名称", "name", "股票简称", "简称", "证券简称", "stock_name"]

    def _first(cols):
        for c in cols:
            if c in spot_df.columns:
                return c
        return None

    code_col = _first(code_col_candidates)
    name_col = _first(name_col_candidates)
    if not name_col:
        return None
    sub = spot_df[spot_df[name_col].astype(str).str.contains(q, case=False, na=False)]
    if sub.empty:
        return None
    if not code_col:
        return None
    raw = sub.iloc[0].get(code_col)
    return normalize_stock_code(str(raw).replace("sh", "").replace("sz", ""))


def _compute_volatility_increase_alert(price_df: pd.DataFrame) -> Dict:
    """
    检测“波动率较前30日上升20%”：
    - recent_vol = last 30 日年化波动率
    - prev_vol = 前 30 日年化波动率
    """
    if price_df is None or price_df.empty or len(price_df) < 70:
        return {"trigger": False}
    df = price_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    returns = df["close"].pct_change().dropna()
    if len(returns) < 60:
        return {"trigger": False}

    recent = returns.tail(30)
    prev = returns.tail(60).head(30)
    if prev.std() == 0:
        return {"trigger": False}
    vol_recent = recent.std() * np.sqrt(252)
    vol_prev = prev.std() * np.sqrt(252)
    if vol_prev <= 0:
        return {"trigger": False}
    ratio = vol_recent / vol_prev
    return {
        "trigger": ratio >= 1.2,
        "vol_recent_annual": float(vol_recent),
        "vol_prev_annual": float(vol_prev),
        "ratio": float(ratio),
    }


def _generate_alerts_for_stocks(
    holdings_codes: List[str],
    stock_latest: Dict[str, Dict],
    price_history: Dict[str, pd.DataFrame],
    comprehensive_risk_map: Dict[str, float],
    detailed_map: Dict[str, Dict],
) -> None:
    """
    更新 st.session_state.alerts
    规则：
    - 综合风险分 > 70 -> 红色
    - 单日跌幅 > 5% -> 红色
    - 波动率较前30日上升20% -> 黄色
    - 环境子维度：公司/地缘/宏观 任一分项 >=65 -> 黄或红（>=75 红）
    """
    today = datetime.now().strftime("%Y-%m-%d")
    existing_keys = set(a.get("key") for a in st.session_state.alerts)

    new_alerts = []
    for code in holdings_codes:
        seen_keys = set(existing_keys) | {a.get("key") for a in new_alerts if a.get("key")}
        info = stock_latest.get(code, {})
        name = info.get("name", code)
        change_pct = info.get("change_pct")
        comp = comprehensive_risk_map.get(code, None)
        level = None
        msg = None
        rule = None
        detail = {}

        if comp is not None and comp > 70:
            level = "red"
            # 归因：取综合风险中分数最高的维度
            dims = {}
            if detailed_map and code in detailed_map:
                d = detailed_map[code]
                dims = {
                    "财务风险": d.get("fin_risk"),
                    "ESG风险": d.get("esg_risk"),
                    "供应链风险": d.get("supply_risk"),
                    "舆情风险": d.get("sentiment_risk"),
                    "量化风险": d.get("quant_risk"),
                    "环境风险": d.get("env_risk"),
                }
            top_dim = None
            try:
                top_dim = max(dims, key=lambda k: float(dims.get(k, 0.0)) if dims.get(k) is not None else -1.0) if dims else None
            except Exception:
                top_dim = None
            msg = f"综合风险分 {comp:.1f} > 70" + (f"，主要由 {top_dim} 触发" if top_dim else "")
            rule = "risk_gt70"
            detail = {"comprehensive_risk": comp, "dimension_risks": dims}

        if change_pct is not None and change_pct <= -5.0:
            # 跌幅条件优先级：红色
            level = "red"
            msg = f"单日跌幅 {change_pct:.2f}% <= -5%"
            rule = "drop_gt5"
            detail = {"daily_change_pct": change_pct}

        # 波动率上升是黄色条件（若红色条件已触发，不再降级）
        if level != "red":
            pd_df = price_history.get(code)
            vinfo = _compute_volatility_increase_alert(pd_df) if pd_df is not None else {"trigger": False}
            if pd_df is not None and not pd_df.empty and vinfo.get("trigger", False):
                level = "yellow"
                msg = "波动率较前30日上升20%"
                rule = "vol_up_20"
                detail = {
                    "vol_recent_annual": vinfo.get("vol_recent_annual"),
                    "vol_prev_annual": vinfo.get("vol_prev_annual"),
                    "ratio": vinfo.get("ratio"),
                }

        if level and rule and msg:
            key = f"{code}_{today}_{rule}"
            if key not in seen_keys:
                new_alerts.append(
                    {
                        "key": key,
                        "code": code,
                        "name": name,
                        "level": level,
                        "rule": rule,
                        "message": msg,
                        "time": datetime.now().strftime("%m-%d %H:%M"),
                        "detail": detail,
                    "status": "new",
                }
                )
                seen_keys.add(key)

        # 分维度环境预警（公司 / 地缘 / 宏观）
        ed = (detailed_map.get(code) or {}).get("env_detail") or {}
        env_rules = [
            ("env_company", ed.get("company_stress_risk"), 65.0, "公司层面新闻信号偏高（经营/合规/资金面）"),
            ("env_geo", ed.get("social_geopolitical_risk"), 65.0, "地缘/国际舆情信号偏高"),
            ("env_macro", ed.get("macro_policy_risk"), 65.0, "宏观与政策利率信号偏高（含美联储/央行/LPR 等）"),
        ]
        for rule_suffix, score, thr, msg_txt in env_rules:
            if score is None:
                continue
            try:
                sc = float(score)
            except Exception:
                continue
            if sc < thr:
                continue
            ekey = f"{code}_{today}_{rule_suffix}"
            if ekey in seen_keys:
                continue
            lvl = "red" if sc >= 75 else "yellow"
            new_alerts.append(
                {
                    "key": ekey,
                    "code": code,
                    "name": name,
                    "level": lvl,
                    "rule": rule_suffix,
                    "message": f"{msg_txt}（{sc:.1f}）",
                    "time": datetime.now().strftime("%m-%d %H:%M"),
                    "detail": {"sub_score": sc, "env_detail": ed},
                    "status": "new",
                }
            )
            seen_keys.add(ekey)

    if new_alerts:
        st.session_state.alerts = (new_alerts + st.session_state.alerts)[:200]


def _build_supply_chain_plot(graph_data: Dict) -> go.Figure:
    """
    用 networkx + plotly 绘制力导向供应链图；节点大小优先来自 risk_engine 的 size
    （由关联强度与波动传导共同决定），见 calculate_supply_chain_risk_simulated。
    """
    nodes, edges = graph_data.get("nodes", []), graph_data.get("edges", [])
    node_meta: Dict[str, Dict] = {n["name"]: n for n in nodes}

    G = nx.Graph()
    for n in nodes:
        ntype = n.get("type", "peer")
        if n.get("size") is not None:
            size = int(n["size"])
        elif ntype == "center":
            size = 28
        elif "weight" in n:
            size = int(12 + float(n["weight"]) * 30)
        else:
            size = 18
        G.add_node(n["name"], node_type=ntype, size=size)

    for u, v, w in edges:
        G.add_edge(u, v, weight=float(w))

    pos = nx.spring_layout(G, seed=42, k=0.6)

    edge_x = []
    edge_y = []
    for e in G.edges():
        x0, y0 = pos[e[0]]
        x1, y1 = pos[e[1]]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line=dict(width=1, color="rgba(100,100,100,0.35)"),
        hoverinfo="none",
    )

    node_x = []
    node_y = []
    node_text = []
    node_sizes = []
    node_colors = []

    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        ntype = G.nodes[node].get("node_type", "peer")
        size = G.nodes[node].get("size", 18)
        node_sizes.append(size)
        color = "rgba(66,165,245,0.95)" if ntype == "center" else "rgba(171,71,188,0.65)" if ntype == "upstream" else "rgba(102,187,106,0.65)"
        node_colors.append(color)
        meta = node_meta.get(node, {})
        rel = meta.get("relevance")
        vol = meta.get("volatility_impact")
        if ntype == "center":
            node_text.append(f"{node}<br>当前分析标的")
        elif rel is not None and vol is not None:
            role = "上游" if ntype == "upstream" else "下游" if ntype == "downstream" else ntype
            node_text.append(f"{node}<br>{role}<br>关联强度 {float(rel):.0%}<br>波动传导 {float(vol):.0%}")
        else:
            node_text.append(f"{node} ({ntype})")

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers",
        hoverinfo="text",
        text=node_text,
        marker=dict(size=node_sizes, color=node_colors, line=dict(width=1, color="rgba(0,0,0,0.2)")),
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        title="产业链关系（节点越大：关联越强且对标的波动传导越显著）",
        showlegend=False,
        height=520,
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig


st.markdown(
    """
<div class="tiandun-hero">
  <h1>天盾 · 投资风险洞察</h1>
  <p>整合行情、财务、舆情与宏观环境，帮助您快速把握关注标的的风险概况。</p>
</div>
""",
    unsafe_allow_html=True,
)

with st.spinner("正在连接行情数据源（AkShare 全市场快照，首次约 10–40 秒，请稍候）…"):
    spot_df_early = _load_spot_quotes()

st.markdown("##### 搜索股票")
with st.form("stock_search_form"):
    c1, c2 = st.columns([4, 1])
    with c1:
        search_q = st.text_input(
            "搜索股票",
            placeholder="输入股票代码或名称，例如 688981 或 中芯国际",
            label_visibility="collapsed",
        )
    with c2:
        do_search = st.form_submit_button("查询")

if do_search and search_q and search_q.strip():
    resolved = _resolve_stock_query(search_q.strip(), spot_df_early)
    if resolved:
        if resolved not in st.session_state.tracked_codes:
            st.session_state.tracked_codes.insert(0, resolved)
            st.session_state.holdings[resolved] = {
                "shares": 100.0,
                "cost": 0.0,
                "name": "",
                "industry": "",
                "virtual": True,
            }
        st.session_state.selected_stock = resolved
        st.rerun()
    else:
        st.error("未找到匹配股票，请尝试其他代码或名称。")

st.subheader("热门板块与示例股票")
st.caption(
    "点击下方板块可切换当前分析标的（默认 10 个板块代表性股票，覆盖制造、金融、新能源、消费、周期等；亦可搜索或侧边栏增删）。"
)
for _row in (0, 5):
    _cols = st.columns(5)
    for _i in range(5):
        _idx = _row + _i
        if _idx >= len(DEFAULT_WATCHLIST):
            break
        item = DEFAULT_WATCHLIST[_idx]
        with _cols[_i]:
            if st.button(f"{item['sector']}\n{item['code']}", key=f"sector_btn_{item['code']}", use_container_width=True):
                st.session_state.selected_stock = item["code"]
                st.rerun()

with st.sidebar:
    st.header("数据与自选")
    if st.button("刷新全部数据"):
        try:
            _load_spot_quotes.clear()
            _load_index_ohlc.clear()
            _load_financial_history.clear()
            _load_latest_financial_metrics.clear()
            _load_news_items.clear()
            _load_esg_hz_table.clear()
            _load_macro_context.clear()
        except Exception:
            pass
        st.rerun()

    with st.expander("记录我的真实持仓（可选）", expanded=False):
        st.caption("填写后将用于盈亏与市值统计；不填则仅使用上方关注列表做风险分析。")
        with st.form("add_holding_form", clear_on_submit=True):
            code_in = st.text_input("股票代码（6 位）", value="")
            shares_in = st.number_input("持股数量", min_value=0, step=100, value=100)
            cost_in = st.number_input("成本价（元）", min_value=0.0, step=0.01, value=0.0)
            submitted = st.form_submit_button("保存到关注并记录持仓")

        if submitted:
            err = _validate_add_holding(code_in, float(shares_in), float(cost_in))
            if err:
                st.error(err)
            else:
                code = normalize_stock_code(code_in)
                meta = _get_stock_name_industry_from_spot(spot_df_early, code)
                st.session_state.holdings[code] = {
                    "shares": float(shares_in),
                    "cost": float(cost_in),
                    "name": meta.get("name", code),
                    "industry": meta.get("industry", ""),
                    "virtual": False,
                }
                if code not in st.session_state.tracked_codes:
                    st.session_state.tracked_codes.insert(0, code)
                st.session_state.selected_stock = code
                st.success(f"已保存：{meta.get('name', code)}")
                st.rerun()

    st.markdown("**当前关注列表**")
    for c in list(st.session_state.tracked_codes)[:20]:
        meta = _get_stock_name_industry_from_spot(spot_df_early, c)
        h = st.session_state.holdings.get(c) or {}
        tag = "示例" if h.get("virtual", True) else "持仓"
        st.caption(f"{meta.get('name', c)} · {c} · {tag}")
        if st.button("移除", key=f"rm_{c}"):
            st.session_state.tracked_codes = [x for x in st.session_state.tracked_codes if x != c]
            st.session_state.holdings.pop(c, None)
            if st.session_state.selected_stock == c:
                st.session_state.selected_stock = st.session_state.tracked_codes[0] if st.session_state.tracked_codes else None
            st.rerun()

holdings: Dict[str, Dict] = st.session_state.holdings
codes = list(dict.fromkeys(st.session_state.tracked_codes))

if not codes:
    st.session_state.tracked_codes = [d["code"] for d in DEFAULT_WATCHLIST]
    _sync_tracked_to_holdings()
    codes = list(dict.fromkeys(st.session_state.tracked_codes))

if st.session_state.selected_stock is None or st.session_state.selected_stock not in codes:
    st.session_state.selected_stock = codes[0]

selected_code = st.session_state.selected_stock

spot_df = spot_df_early

now = datetime.now()
end_date = now.strftime("%Y%m%d")
start_date = (now - timedelta(days=420)).strftime("%Y%m%d")

with st.spinner(
    "正在拉取指数、ESG 表、宏观语境与各关注标的日线/财务/新闻（默认 10 只示例股并行请求，首次可能较慢；可在侧边栏移除部分标的后点刷新以加速）…"
):
    # index (HS300)
    index_df = _load_index_ohlc(start_date=start_date, end_date=end_date)
    if index_df is None or index_df.empty:
        st.warning("指数基准（沪深300）数据获取失败：Beta/对比指标可能缺失。")

    # 计算 index returns
    if index_df is not None and not index_df.empty and "close" in index_df.columns:
        idx_ret = index_df.copy()
        idx_ret["date"] = pd.to_datetime(idx_ret["date"])
        index_returns = idx_ret.set_index("date")["close"].pct_change().dropna()
    else:
        index_returns = pd.Series(dtype=float)

    spot_df = _load_spot_quotes()
    esg_table = _load_esg_hz_table()
    macro_ctx = _load_macro_context()

    stock_latest: Dict[str, Dict] = {}
    price_history: Dict[str, pd.DataFrame] = {}
    financial_latest: Dict[str, Dict] = {}
    financial_risk_map: Dict[str, float] = {}
    sentiment_daily_map: Dict[str, pd.DataFrame] = {}
    esg_events_map: Dict[str, List[Dict]] = {}
    supply_chain_graph_map: Dict[str, Dict] = {}
    quant_metrics_map: Dict[str, Dict] = {}
    comprehensive_risk_map: Dict[str, float] = {}
    detailed_map: Dict[str, Dict] = {}

    # 关注列表：先并行拉取各股 I/O（日线/财务/新闻），再在主线程算风险；FinBERT 仅对当前选中标的运行以显著提速
    _sync_tracked_to_holdings()
    bundles: Dict[str, tuple] = {}
    n_codes = max(1, len(codes))
    max_workers = min(8, n_codes)
    if max_workers <= 1:
        for code in codes:
            try:
                _, quote, hist, fh, fl, news = _fetch_stock_io_bundle(
                    code, spot_df, start_date, end_date
                )
                bundles[code] = (quote, hist, fh, fl, news)
            except Exception as e:
                st.warning(f"数据拉取失败：{code}，{e}")
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            future_to_code = {
                ex.submit(_fetch_stock_io_bundle, c, spot_df, start_date, end_date): c for c in codes
            }
            for fut in as_completed(future_to_code):
                code = future_to_code[fut]
                try:
                    c, quote, hist, fh, fl, news = fut.result()
                    bundles[c] = (quote, hist, fh, fl, news)
                except Exception as e:
                    st.warning(f"数据拉取失败：{code}，{e}")

    disable_fb = os.environ.get("TIANDUN_DISABLE_FINBERT", "").lower() in ("1", "true", "yes")

    for code in codes:
        try:
            if code not in bundles:
                continue
            quote, hist, fin_hist, fin_latest, news_items = bundles[code]
            price_history[code] = hist

            stock_latest[code] = quote

            h_rec = st.session_state.holdings.get(code) or {}
            if h_rec.get("virtual") and quote.get("price") is not None:
                st.session_state.holdings[code]["cost"] = float(quote["price"])
            if quote.get("name"):
                st.session_state.holdings[code]["name"] = quote.get("name", code)
            ind_q = quote.get("industry", "")
            if ind_q:
                st.session_state.holdings[code]["industry"] = ind_q

            # 用实时行情兜底 PE/PB（来自市盈率-动态/市净率字段）
            if fin_latest is None:
                fin_latest = {}
            if fin_latest.get("pe_ratio") is None and quote.get("pe_ratio") is not None:
                fin_latest["pe_ratio"] = quote.get("pe_ratio")
            if fin_latest.get("pb_ratio") is None and quote.get("pb_ratio") is not None:
                fin_latest["pb_ratio"] = quote.get("pb_ratio")
            financial_latest[code] = fin_latest

            fin_risk, fin_risk_detail = calculate_financial_risk(fin_latest)
            financial_risk_map[code] = fin_risk

            # 新闻/ESG/舆情
            news_items_for_model = [{"date": it["date"], "title": it["title"]} for it in news_items]

            esg_row_dict = fetcher.find_esg_hz_row(esg_table, code)
            esg_risk, esg_events, esg_detail = calculate_esg_risk_combined(news_items_for_model, esg_row_dict)
            esg_events_map[code] = esg_events

            industry = quote.get("industry", "") or holdings[code].get("industry", "")
            env_detail = score_environment_bundle(
                news_items_for_model,
                macro_ctx.get("global") or [],
                macro_ctx.get("calendar"),
                industry=industry,
                stock_name=str(quote.get("name", code) or code),
            )
            env_risk = float(env_detail.get("environment_risk", 50.0))

            sentiment_df_raw = _seed_sentiment_daily(news_items_for_model)
            sentiment_risk, sentiment_df = calculate_sentiment_daily_risk(sentiment_df_raw)
            sentiment_daily_map[code] = sentiment_df.assign(sentiment_risk=sentiment_df["sentiment_risk"]) if not sentiment_df.empty else sentiment_df

            finbert_daily_df = pd.DataFrame(columns=["date", "finbert_score"])
            finbert_mean: Optional[float] = None
            finbert_note = ""
            run_finbert = code == selected_code and not disable_fb
            if run_finbert:
                try:
                    from modules.finbert_sentiment import compute_finbert_daily_curve

                    finbert_daily_df, finbert_mean, finbert_note = compute_finbert_daily_curve(
                        news_items_for_model,
                        max_titles=24,
                    )
                except Exception:
                    finbert_note = "FinBERT 新闻情感未启用：请安装 transformers 与 torch，并保证可下载模型（详见 requirements-voice.txt）。"
            elif code == selected_code and disable_fb:
                finbert_note = "已跳过 FinBERT（环境变量 TIANDUN_DISABLE_FINBERT=1）。"

            # 供应链风险（模拟逻辑，基于行业）
            supply_risk, supply_graph = calculate_supply_chain_risk_simulated(
                industry=industry,
                stock_name=quote.get("name", code),
                stock_code=code,
            )
            supply_chain_graph_map[code] = supply_graph

            # 量化风险（1年数据）
            price_1y = price_history[code]
            if price_1y is not None and not price_1y.empty and len(price_1y) > 260:
                # 尽量取最后一年交易日
                price_1y = price_1y.tail(260).reset_index(drop=True)

            quant_risk, quant_detail = calculate_quant_risk(
                price_df=price_1y if price_1y is not None else pd.DataFrame(),
                index_df=index_df,
                financial_history=fin_hist,
            )
            quant_metrics_map[code] = quant_detail

            comprehensive, comp_detail = calculate_comprehensive_risk(
                financial_risk=fin_risk,
                esg_risk=esg_risk,
                supply_chain_risk=supply_risk,
                sentiment_risk=sentiment_risk,
                quant_risk=quant_risk,
                environment_risk=env_risk,
            )
            comprehensive_risk_map[code] = comprehensive

            detailed_map[code] = {
                "quote": quote,
                "fin_latest": fin_latest,
                "fin_risk": fin_risk,
                "fin_risk_detail": fin_risk_detail,
                "esg_risk": esg_risk,
                "esg_events": esg_events,
                "esg_detail": esg_detail,
                "esg_rating_row": esg_row_dict,
                "sentiment_risk": sentiment_risk,
                "sentiment_df": sentiment_df,
                "finbert_daily_df": finbert_daily_df,
                "finbert_mean": finbert_mean,
                "finbert_note": finbert_note,
                "supply_risk": supply_risk,
                "supply_graph": supply_graph,
                "quant_risk": quant_risk,
                "quant_detail": quant_detail,
                "env_risk": env_risk,
                "env_detail": env_detail,
                "comprehensive_risk": comprehensive,
            }
        except Exception as e:
            # 保底：该股票的部分维度可能缺失，但不让整个 app 崩溃
            st.warning(f"计算失败：{code}，错误：{e}")
            continue

    # 组合指标：按市值加权的综合风险分
    # 权重使用最新实时价与用户持股数
    mv_map = {}
    for code in codes:
        p = stock_latest.get(code, {}).get("price")
        if p is None:
            continue
        mv_map[code] = float(holdings[code]["shares"]) * float(p)
    total_mv = sum(mv_map.values()) if mv_map else 0.0
    weights = {c: mv_map[c] / total_mv for c in mv_map} if total_mv > 0 else {}
    weighted_comprehensive_risk = 0.0
    for code, w in weights.items():
        weighted_comprehensive_risk += w * float(comprehensive_risk_map.get(code, 0.0))

    # 组合 Sharpe / Beta / 最大回撤
    portfolio_metrics = calculate_portfolio_metrics(
        holdings=holdings,
        quotes=stock_latest,
        price_history=price_history,
        index_returns=index_returns,
        rf_annual=0.0,
    )

    # 生成实时预警（写入 session_state，仅同会话生效）
    _generate_alerts_for_stocks(
        holdings_codes=codes,
        stock_latest=stock_latest,
        price_history=price_history,
        comprehensive_risk_map=comprehensive_risk_map,
        detailed_map=detailed_map,
    )


if total_mv <= 0:
    st.warning("当前关注组合参考市值为 0：可能因行情暂不可用或代码无效。可点击侧栏「刷新全部数据」后重试。")
elif any((stock_latest.get(c) or {}).get("price_source") == "ohlc_last_close" for c in codes):
    st.info("提示：当前至少一只股票的市值按 **最新日线收盘价** 估算（实时行情接口暂不可用）。")

if total_mv > 0:
    icon, _ = score_level(weighted_comprehensive_risk)
    wcr_display = f"{icon} {weighted_comprehensive_risk:.1f}"
else:
    icon, wcr_display = "—", "暂无"

top_c1, top_c2, top_c3, top_c4 = st.columns(4)
_all_demo = all((holdings.get(c) or {}).get("virtual", True) for c in codes)
_top_note = "（以下为示例关注等权参考）" if _all_demo else ""
top_c1.metric("关注组合参考市值" + _top_note, f"￥{portfolio_metrics.get('total_market_value', 0.0):,.2f}")
top_c2.metric("关注组合综合风险（市值加权）", wcr_display)
shv = portfolio_metrics.get("sharpe", None)
bhv = portfolio_metrics.get("beta", None)
sharpe_str = "暂缺" if total_mv > 0 and shv is None else (f"{shv}" if shv is not None else "暂缺")
beta_str = "暂缺" if total_mv > 0 and bhv is None else (f"{bhv}" if bhv is not None else "暂缺")
top_c3.metric("组合夏普比率", sharpe_str)
top_c4.metric("组合Beta(沪深300)", beta_str)

with st.expander("市场环境速览", expanded=False):
    st.caption("含海外利率、财经日历与全球快讯。右侧快讯已按您当前选中股票所属行业做相关性筛选。")
    try:
        mc = macro_ctx
    except NameError:
        mc = _load_macro_context()
    fed_df = mc.get("fed") if isinstance(mc, dict) else pd.DataFrame()
    cal_df = mc.get("calendar") if isinstance(mc, dict) else pd.DataFrame()
    glob_list = mc.get("global") if isinstance(mc, dict) else []

    sel = st.session_state.selected_stock or (codes[0] if codes else None)
    d_sel = detailed_map.get(sel) if sel and detailed_map else None
    q_sel = (d_sel or {}).get("quote") or {}
    ind_sel = str(q_sel.get("industry") or (holdings.get(sel) or {}).get("industry") or "")
    name_sel = str(q_sel.get("name") or (holdings.get(sel) or {}).get("name") or sel or "")

    if fed_df is not None and not fed_df.empty:
        st.subheader("美联储利率（序列节选）")
        show_fed = fed_df.tail(8)
        st.dataframe(show_fed, use_container_width=True)
    else:
        st.info("美联储利率序列暂不可用（网络或接口限制）。")

    ccal, cglob = st.columns(2)
    with ccal:
        st.subheader("财经日历（节选）")
        if cal_df is not None and not cal_df.empty:
            st.dataframe(cal_df.head(18), use_container_width=True, height=280)
        else:
            st.info("经济日历暂不可用。")
    with cglob:
        st.subheader("与当前选中股相关的国际政治/政策快讯")
        if glob_list and ind_sel:
            rel_rows = filter_global_news_for_stock(glob_list, ind_sel, name_sel, min_relevance=0.14, limit=18)
            if rel_rows:
                disp = []
                for it in rel_rows:
                    disp.append(
                        {
                            "相关性": round(float(it.get("intl_relevance", 0)), 3),
                            "命中主题": " / ".join(it.get("intl_themes") or []),
                            "标题": (it.get("title") or "")[:100],
                            "传导说明": (it.get("impact_reason") or "")[:200],
                            "时间": str(it.get("date") or ""),
                        }
                    )
                st.dataframe(pd.DataFrame(disp), use_container_width=True, height=280)
            else:
                st.info("当前快讯中未识别到与该股行业传导相关的国际政治/政策主题（或阈值下无条目）。")
        elif not glob_list:
            st.info("全球快讯暂不可用。")
        else:
            st.info("缺少行业信息，无法进行行业—国际主题相关性筛选。")

with st.expander("综合风险分如何理解", expanded=False):
    st.markdown(
        """
        综合风险将财务、ESG、供应链、舆情、量价特征以及宏观与地缘环境六个方面合并为一条总分，便于横向比较。
        系统会同时关注「哪一类风险最高」与「各类风险的平均压力」，因此单一维度突出时也会反映在总分上。
        分数越高表示需要留意的因素越多，并不等同于必然亏损或必然下跌。
        各分项的计算方式可在下方「个股分析」对应标签页末尾的延展说明中查看。
        """
    )

# -------------------- 关注列表明细表 --------------------
rows = []
for code in codes:
    d = detailed_map.get(code)
    if not d:
        continue
    q = d["quote"]
    shares = float(holdings[code]["shares"])
    cost = float(holdings[code]["cost"])
    cur_price = q.get("price")
    change_pct = q.get("change_pct")
    mv = shares * cur_price if cur_price is not None else 0.0
    pnl = (cur_price - cost) * shares if cur_price is not None else None
    pnl_pct = (cur_price - cost) / cost * 100.0 if (cur_price is not None and cost > 0) else None
    is_virt = holdings.get(code, {}).get("virtual", True)
    rows.append(
        {
            "股票代码": code,
            "名称": holdings.get(code, {}).get("name") or q.get("name", code),
            "类型": "示例关注" if is_virt else "已录入持仓",
            "数量": int(shares),
            "参考成本": round(cost, 2),
            "当前价": round(cur_price, 4) if cur_price is not None else None,
            "参考市值": round(mv, 2),
            "涨跌幅%": round(change_pct, 3) if change_pct is not None else None,
            "浮动盈亏": "—" if is_virt else (round(pnl, 2) if pnl is not None else None),
            "浮动盈亏%": "—" if is_virt else (round(pnl_pct, 3) if pnl_pct is not None else None),
            "综合风险分": float(d["comprehensive_risk"]),
        }
    )

df_positions = pd.DataFrame(rows)
if df_positions.empty:
    st.warning("暂无可展示的关注标的，请稍后刷新或检查网络。")
    st.stop()

st.markdown("### 关注列表与风险一览")
st.dataframe(df_positions.sort_values("综合风险分", ascending=False), use_container_width=True)

st.markdown("#### 查看详情")
for code in df_positions["股票代码"].tolist():
    name = df_positions.loc[df_positions["股票代码"] == code, "名称"].iloc[0]
    if st.button(f"查看详情：{name} ({code})", key=f"detail_{code}"):
        st.session_state.selected_stock = code
        st.rerun()


# -------------------- 风险趋势图：选中股票 --------------------
st.markdown("### 风险趋势（近 30 天）")
trend_code = selected_code if selected_code in detailed_map else df_positions["股票代码"].iloc[0]
trend_data = detailed_map.get(trend_code)
if trend_data and trend_data.get("sentiment_df") is not None:
    hist = price_history.get(trend_code, pd.DataFrame())
    if hist is not None and not hist.empty:
        last_60 = hist.tail(200).reset_index(drop=True)
        # sentiment_df 已由 app 计算出 sentiment_risk 字段（calculate_sentiment_daily_risk 输出）
        sentiment_df = trend_data.get("sentiment_df", pd.DataFrame())
        risk_trend_df = calculate_daily_composite_risk_trend(
            price_df=last_60[["date", "close"]].rename(columns={"close": "close"}),
            sentiment_daily_df=sentiment_df,
            financial_risk=trend_data["fin_risk"],
            esg_risk=trend_data["esg_risk"],
            supply_chain_risk=trend_data["supply_risk"],
            environment_risk=float(trend_data.get("env_risk", 50.0)),
        )
        if not risk_trend_df.empty:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=risk_trend_df["date"], y=risk_trend_df["risk_score"], mode="lines+markers", line=dict(width=2)))
            fig.update_layout(
                title=f"{trend_data['quote'].get('name', trend_code)} 综合风险变化（约近30个交易日）",
                xaxis_title="日期",
                yaxis_title="综合风险",
                height=360,
                margin=dict(l=10, r=10, t=60, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)


# -------------------- 个股深度分析 --------------------
st.divider()
st.markdown("## 个股深度分析")
detail_code = trend_code
detail_data = detailed_map.get(detail_code)

if detail_data:
    with st.expander("综合风险分是如何合成的", expanded=False):
        st.markdown(
            """
            页面上的综合风险分，是在财务、ESG、供应链、舆情、市场表现以及宏观与地缘环境六个维度上分别打分后，
            既考虑「最突出的那一类风险」，也考虑「整体压力水平」，再合并为一条总分，便于您快速把握轻重缓急。
            下方各标签页展示分项得分；若需了解某一维度的具体含义，请在该标签页底部打开对应延展说明。
            """
        )

    tabs = st.tabs(["财务风险", "ESG风险", "供应链风险", "舆情情绪", "宏观与环境", "量化风险"])

    # 1) 财务风险
    with tabs[0]:
        fin = detail_data["fin_latest"]
        fin_risk = detail_data["fin_risk"]
        icon_fin, _ = score_level(fin_risk)
        st.metric("财务风险得分", f"{icon_fin} {fin_risk:.1f}")

        pe = fin.get("pe_ratio")
        pb = fin.get("pb_ratio")
        roe = fin.get("roe")
        rev_g = fin.get("revenue_growth")
        def _fmt(x):
            return "暂缺" if x is None else f"{x}"

        st.write(
            f"市盈率 PE：{_fmt(pe)}　市净率 PB：{_fmt(pb)}　净资产收益率 ROE：{_fmt(roe)}　营收增长：{_fmt(rev_g)}"
        )

        fin_detail = detail_data.get("fin_risk_detail", {})
        pe_score = fin_detail.get("pe_score", None)
        pb_score = fin_detail.get("pb_score", None)
        roe_score = fin_detail.get("roe_score", None)
        rev_score = fin_detail.get("revenue_growth_score", None)
        with st.expander("财务风险得分如何理解", expanded=False):
            st.markdown(
                """
                系统根据市盈率、市净率、净资产收益率以及营收增长等公开财务指标，与常见经验区间对照后给出风险倾向。
                某一指标偏离越大，对分数的贡献越明显；若个别数据暂时无法获取，会以中性方式处理，避免夸大或低估。
                该得分用于辅助观察基本面压力，不能替代专业估值或审计结论。
                """
            )
        if pe_score is not None and pe_score >= 60:
            st.error("PE 偏高：估值压力可能较大。")
        elif pe_score is not None and pe_score >= 40:
            st.warning("PE 中等偏高：需关注后续盈利兑现。")
        else:
            st.success("PE 相对可控。")

        if roe_score is not None and roe_score >= 60:
            st.error("ROE 较弱：盈利能力/资本效率需重点跟踪。")

        if rev_score is not None and rev_score >= 60:
            st.warning("营收增长偏弱或为负：基本面弹性不足可能增加风险。")

        # 估值相对行业（抽样同行业：最多5只）
        industry = detail_data["quote"].get("industry", "") or holdings[detail_code].get("industry", "")
        if industry and not spot_df.empty and "所属行业" in spot_df.columns and "代码" in spot_df.columns:
            df_sp = spot_df.copy()
            mask = df_sp["所属行业"].astype(str) == str(industry)
            peer_codes = []
            for c in df_sp.loc[mask, "代码"].astype(str).tolist():
                cc = normalize_stock_code(c.replace("sh", "").replace("sz", ""))
                if cc and cc != detail_code:
                    peer_codes.append(cc)
            peer_codes = list(dict.fromkeys(peer_codes))[:5]

            pe_peers = []
            pb_peers = []
            for pc in peer_codes:
                fin_pc = _load_latest_financial_metrics(pc)
                if fin_pc.get("pe_ratio") is not None:
                    pe_peers.append(float(fin_pc["pe_ratio"]))
                if fin_pc.get("pb_ratio") is not None:
                    pb_peers.append(float(fin_pc["pb_ratio"]))

            cur_pe = pe
            cur_pb = pb
            if pe_peers:
                peer_pe_mean = float(np.nanmean(pe_peers))
                if cur_pe is not None and cur_pe > peer_pe_mean:
                    st.warning(f"PE 相对行业（样本均值）偏高：{cur_pe:.2f} vs {peer_pe_mean:.2f}")
                elif cur_pe is not None:
                    st.success(f"PE 相对行业（样本均值）偏低/接近：{cur_pe:.2f} vs {peer_pe_mean:.2f}")
            if pb_peers:
                peer_pb_mean = float(np.nanmean(pb_peers))
                if cur_pb is not None and cur_pb > peer_pb_mean:
                    st.warning(f"PB 相对行业（样本均值）偏高：{cur_pb:.2f} vs {peer_pb_mean:.2f}")
                elif cur_pb is not None:
                    st.success(f"PB 相对行业（样本均值）偏低/接近：{cur_pb:.2f} vs {peer_pb_mean:.2f}")

    # 2) ESG风险
    with tabs[1]:
        esg_risk = detail_data["esg_risk"]
        icon_esg, _ = score_level(esg_risk)
        st.metric("ESG风险得分", f"{icon_esg} {esg_risk:.1f}")
        esg_meta = detail_data.get("esg_detail") or {}
        esg_row = detail_data.get("esg_rating_row")

        with st.expander("ESG 风险得分如何理解", expanded=False):
            st.markdown(
                """
                一方面参考公开渠道提供的 ESG 评级与分项表现：环境、社会、公司治理表现越好，对应风险倾向越低。
                另一方面扫描近期新闻标题中与环保、合规、安全等相关的负面表述，作为事件层面的补充。
                若两者都能获取，会兼顾中长期评级与短期舆情；若仅有其一，则以可用部分为主。
                评级更新频率与覆盖范围以数据提供方为准。
                """
            )

        if esg_row:
            st.subheader("公开 ESG 评级摘要")
            show = {
                "股票": f"{esg_row.get('stock_name', '')} ({esg_row.get('symbol', '')})",
                "ESG评分(越高越好)": esg_row.get("esg_score"),
                "ESG等级": esg_row.get("esg_grade"),
                "环境": esg_row.get("env_score"),
                "社会": esg_row.get("social_score"),
                "公司治理": esg_row.get("gov_score"),
                "数据源": esg_row.get("data_source", ""),
            }
            _esg_df = pd.DataFrame([show]).T
            _esg_df.columns = ["内容"]
            st.dataframe(_esg_df, use_container_width=True)
        else:
            st.warning("当前全市场 ESG 表中未匹配到该股票代码（或接口暂时失败）。已仅使用新闻层计算。")

        c1, c2, c3 = st.columns(3)
        if esg_meta.get("r_rating") is not None:
            c1.metric("来自评级的风险倾向", f"{esg_meta['r_rating']:.1f}")
        else:
            c1.metric("来自评级的风险倾向", "暂无")
        c2.metric("来自新闻事件的风险倾向", f"{esg_meta.get('r_news', 0):.1f}")
        c3.metric("综合方式", esg_meta.get("fusion", "—"))

        events = detail_data.get("esg_events", [])
        st.subheader("近期新闻中与 ESG 相关的提示")
        if not events:
            st.info("近期新闻标题中未命中预设 ESG 负面关键词（或新闻数据源受限）。评级层仍可能来自华证表。")
        else:
            for ev in events:
                title = ev.get("title", "")
                kw = ev.get("keyword", "")
                dt = ev.get("date", "")
                w = ev.get("weight", 0)
                with st.expander(f"{dt.date() if hasattr(dt,'date') else dt} · 关键词：{kw} · 权重 {w}"):
                    st.write(title)

    # 3) 供应链风险
    with tabs[2]:
        supply_risk = detail_data["supply_risk"]
        icon_supply, _ = score_level(supply_risk)
        st.metric("供应链风险得分", f"{icon_supply} {supply_risk:.1f}")
        with st.expander("供应链风险得分如何理解", expanded=False):
            st.markdown(
                """
                在缺少完整合同级供应链数据时，系统按行业公开产业链角色展示上下游节点，并据此给出相对风险倾向。
                对半导体制造等已配置代码，节点为产业链中常见的上市主体；圆点大小由「关联强度」与「波动传导」共同决定（两者越高则越大），数值为模型化示意而非实时回归结果。
                不替代公告与投研尽调，仅供理解产业链位置与传导直觉。
                """
            )
        graph_data = detail_data["supply_graph"]
        fig_graph = _build_supply_chain_plot(graph_data)
        st.plotly_chart(fig_graph, use_container_width=True)
        nodes = graph_data.get("nodes", []) if graph_data else []
        ups = [n["name"] for n in nodes if n.get("type") == "upstream"]
        downs = [n["name"] for n in nodes if n.get("type") == "downstream"]
        if ups:
            st.write("上游（示例）：" + "，".join(ups))
        if downs:
            st.write("下游（示例）：" + "，".join(downs))

    # 4) 舆情情绪（作品介绍书：新闻情感曲线 + FinBERT + 电话会声学/文本双重情绪）
    with tabs[3]:
        sent_df = detail_data.get("sentiment_df", pd.DataFrame())
        sent_risk = detail_data["sentiment_risk"]
        icon_sent, _ = score_level(sent_risk)
        st.metric("舆情情绪风险得分", f"{icon_sent} {sent_risk:.1f}")

        st.subheader("近期新闻情感曲线")
        st.caption(
            "与作品说明一致：一侧为基于关键词的舆情倾向；另一侧为财经预训练模型 FinBERT 对新闻标题的文本情感（约 −1～1，越高越偏积极）。"
        )
        fdf = detail_data.get("finbert_daily_df")
        if fdf is None:
            fdf = pd.DataFrame()
        fnote = detail_data.get("finbert_note") or ""
        if fnote:
            st.caption(fnote)

        fig_news = go.Figure()
        if sent_df is not None and not sent_df.empty:
            plot_df = sent_df.copy()
            plot_df["date"] = pd.to_datetime(plot_df["date"])
            plot_df = plot_df.tail(30)
            fig_news.add_trace(
                go.Scatter(
                    x=plot_df["date"],
                    y=plot_df["sentiment_score"],
                    mode="lines+markers",
                    name="关键词舆情倾向",
                )
            )
        if fdf is not None and not fdf.empty:
            fb = fdf.copy()
            fb["date"] = pd.to_datetime(fb["date"])
            fb = fb.tail(30)
            fig_news.add_trace(
                go.Scatter(
                    x=fb["date"],
                    y=fb["finbert_score"],
                    mode="lines+markers",
                    name="FinBERT 文本情感",
                )
            )
        if fig_news.data:
            fig_news.update_layout(
                title="新闻舆情：关键词与 FinBERT 对照",
                xaxis_title="日期",
                yaxis_title="得分（约 −1～1）",
                height=360,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_news, use_container_width=True)
        else:
            st.info("暂无可用新闻标题，无法绘制新闻情感曲线。")

        fmean = detail_data.get("finbert_mean")
        if fmean is not None:
            st.metric("近期标题 FinBERT 平均情感", f"{fmean:.3f}", help="对最多 24 条标题逐条打分后取平均，仅供参考")

        st.subheader("电话会情绪分析（上传录音）")
        st.caption(
            "作品说明中的多模态能力：对业绩说明会等录音做语音转写，并结合声学情绪与转写文本情感，给出综合判断（紧张/自信/回避等与高风险提示）。"
            " 需安装语音模块依赖，见 requirements-voice.txt。"
        )
        up_audio = st.file_uploader(
            "上传电话会录音（wav / mp3）",
            type=["wav", "mp3"],
            key=f"call_audio_{detail_code}",
        )
        if up_audio is not None and st.button("分析本段录音", key=f"run_call_{detail_code}"):
            suf = Path(up_audio.name).suffix.lower() or ".wav"
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=suf) as tmp:
                    tmp.write(up_audio.getvalue())
                    tmp_path = tmp.name
                try:
                    from modules.voice_emotion import analyze_audio

                    with st.spinner("正在转写并分析情绪（首次会下载模型，可能较慢）…"):
                        call_res = analyze_audio(tmp_path, whisper_model="base")
                    st.session_state[f"last_call_analysis_{detail_code}"] = call_res
                finally:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
            except Exception as ex:
                st.error(f"分析失败：{ex}")

        last_call = st.session_state.get(f"last_call_analysis_{detail_code}")
        if last_call:
            st.markdown("**最近一次电话会分析结果**")
            c_a, c_b, c_c = st.columns(3)
            c_a.metric("声学情绪", last_call.get("acoustic_emotion", "—"))
            c_b.metric("声学置信度", f"{float(last_call.get('acoustic_confidence', 0)):.2f}")
            c_c.metric("综合判定", last_call.get("combined_emotion", "—"))
            st.write("**转写摘要**：", (last_call.get("text") or "")[:800])
            st.write(
                f"**转写文本情感（FinBERT）**：{float(last_call.get('text_sentiment', 0)):.3f}"
            )
            if last_call.get("notes"):
                st.info(last_call["notes"])

        with st.expander("舆情与电话会情绪如何理解", expanded=False):
            st.markdown(
                """
                本页与作品设计书一致，分为两条线：

                **新闻侧**：用公开财经新闻标题画出「情感随时间」的变化。关键词法反应字面褒贬词；
                FinBERT 则在财经语料上训练，更适合捕捉财务语境下的乐观或悲观措辞。两者对照阅读，可减少单一方法的偏差。

                **电话会侧**：上传公司业绩说明会等录音后，系统先转写为文本，再分别从「声音特征」与「转写文字」估计管理层语气倾向，
                并按作品设定的规则合并为是否「高风险」等提示。电话会分析依赖额外安装包与本地/在线模型，若未安装会提示失败原因。

                以上内容均为辅助信息，不构成投资建议。
                """
            )

    # 5) 宏观与环境（地缘 / 政策利率 / 公司层面）
    with tabs[4]:
        env_detail = detail_data.get("env_detail") or {}
        er = float(detail_data.get("env_risk", env_detail.get("environment_risk", 50.0)))
        icon_e, _ = score_level(er)
        st.metric("环境风险综合得分", f"{icon_e} {er:.1f}")
        ec = float(env_detail.get("company_stress_risk", 50.0))
        eg = float(env_detail.get("social_geopolitical_risk", 50.0))
        em = float(env_detail.get("macro_policy_risk", 50.0))
        m1, m2, m3 = st.columns(3)
        ic1, _ = score_level(ec)
        ic2, _ = score_level(eg)
        ic3, _ = score_level(em)
        m1.metric("公司层面", f"{ic1} {ec:.1f}", help="来自该股新闻中经营与合规相关表述")
        m2.metric("地缘与国际", f"{ic2} {eg:.1f}", help="与该股行业相关的国际形势类信息")
        m3.metric("宏观与政策利率", f"{ic3} {em:.1f}", help="利率与政策类信息经行业相关性筛选后计入")

        st.caption(f"当前标的所属行业归类：{env_detail.get('industry_cluster', '—')}")

        st.subheader("可能对股价有传导的国际政治/政策新闻（已筛）")
        rel_list = env_detail.get("related_intl_news") or []
        if rel_list:
            show_df = []
            for it in rel_list:
                show_df.append(
                    {
                        "相关性": round(float(it.get("intl_relevance", 0)), 3),
                        "主题": " / ".join(it.get("intl_themes") or []),
                        "标题": (it.get("title") or "")[:120],
                        "传导逻辑": (it.get("impact_reason") or "")[:260],
                        "时间": str(it.get("date") or ""),
                    }
                )
            st.dataframe(pd.DataFrame(show_df), use_container_width=True, height=320)
        else:
            st.info("当前未识别到与该股行业敏感度相匹配的国际政治/政策类快讯（或数据源暂空）。")

        with st.expander("宏观与环境风险如何理解", expanded=False):
            st.markdown(
                """
                公司层面主要依据该股公开新闻中与经营、合规、资金相关的表述。
                地缘与宏观层面会结合全球财经快讯、财经日历以及该股新闻，并先判断各类国际政治与政策话题与您所关注股票所属行业的关联程度，
                只对关联度较高的内容赋予更高权重，避免无关国际花边新闻干扰判断。
                页面上方表格仅展示被认为可能与该股存在传导关系的条目，并简要说明理由。
                以上为辅助信息整理，不构成投资建议。
                """
            )

        # 六维雷达图（形象展示）
        fig_radar = go.Figure()
        fig_radar.add_trace(
            go.Scatterpolar(
                r=[
                    float(detail_data.get("fin_risk", 0)),
                    float(detail_data.get("esg_risk", 0)),
                    float(detail_data.get("supply_risk", 0)),
                    float(detail_data.get("sentiment_risk", 0)),
                    float(detail_data.get("quant_risk", 0)),
                    float(detail_data.get("env_risk", 0)),
                ],
                theta=["财务", "ESG", "供应链", "舆情", "量化", "环境"],
                fill="toself",
                name="风险分",
            )
        )
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            showlegend=False,
            height=420,
            title="六维风险雷达（0~100，越高越需关注）",
        )
        st.plotly_chart(fig_radar, use_container_width=True)

        with st.expander("查看用于打分的原文片段（节选）", expanded=False):
            hc, hg, hm = st.columns(3)
            with hc:
                st.caption("公司相关")
                for h in env_detail.get("hits_company") or []:
                    st.write(f"· {h.get('keyword')} — {str(h.get('text', ''))[:100]}")
            with hg:
                st.caption("地缘与国际（已按关联度加权）")
                for h in env_detail.get("hits_geo") or []:
                    rw = h.get("rel_weight", "")
                    st.write(f"· {h.get('keyword')}（关联度 {rw}）— {str(h.get('text', ''))[:90]}")
            with hm:
                st.caption("宏观与政策（已按关联度加权）")
                for h in env_detail.get("hits_macro") or []:
                    rw = h.get("rel_weight", "")
                    st.write(f"· {h.get('keyword')}（关联度 {rw}）— {str(h.get('text', ''))[:90]}")

    # 6) 量化风险
    with tabs[5]:
        quant_risk = detail_data["quant_risk"]
        icon_quant, _ = score_level(quant_risk)
        st.metric("量化风险得分", f"{icon_quant} {quant_risk:.1f}")
        qd = detail_data.get("quant_detail", {}) or {}
        annual_vol = qd.get("annual_volatility", None)
        max_dd = qd.get("max_drawdown_pct", None)
        sharpe = qd.get("sharpe", None)
        beta = qd.get("beta", None)
        downside = qd.get("downside_risk_annual", None)
        val_pct = qd.get("valuation_percentile", None)

        max_dd_str = f"{max_dd:.2f}%" if isinstance(max_dd, (int, float)) and max_dd is not None else "暂缺"
        st.write(
            f"年化波动率：{annual_vol}　最大回撤：{max_dd_str}　夏普比率：{sharpe}　Beta：{beta}"
        )
        st.write(f"下行风险（年化）：{downside}　估值在历史区间中的相对位置：{val_pct}")

        with st.expander("量化风险得分如何理解", expanded=False):
            st.markdown(
                """
                主要从价格波动的剧烈程度、历史回撤、与市场整体波动的联动程度等角度综合评估。
                同时会参考估值在历史区间中的相对位置，帮助判断当前价格是否处于相对极端区域。
                该维度侧重市场表现特征，需与基本面等信息一并参考。
                """
            )

        # 与行业基准对比（轻量：抽样同行业最多5只）
        industry = detail_data["quote"].get("industry", "") or holdings[detail_code].get("industry", "")
        if industry:
            st.subheader("与行业基准对比（抽样）")
            peer_codes = []
            if "所属行业" in spot_df.columns and "代码" in spot_df.columns:
                df_sp = spot_df.copy()
                mask = df_sp["所属行业"].astype(str) == str(industry)
                tmp_codes = df_sp.loc[mask, "代码"].astype(str).tolist()
                # 去掉 sh/sz 前缀并归一化
                for c in tmp_codes:
                    cc = normalize_stock_code(c.replace("sh", "").replace("sz", ""))
                    if cc and cc != detail_code:
                        peer_codes.append(cc)
                peer_codes = list(dict.fromkeys(peer_codes))[:5]
            if not peer_codes:
                st.info("行业同类样本不足，无法对比。")
            else:
                # 简化展示：仅对比波动率与Beta（减少 API 次数）
                vol_list = []
                beta_list = []
                for pc in peer_codes:
                    try:
                        ph = _load_stock_ohlc(pc, start_date=start_date, end_date=end_date)
                        fin_hist_pc = _load_financial_history(pc)
                        # 量化只取近1年
                        ph_1y = ph.tail(260).reset_index(drop=True) if ph is not None and not ph.empty else pd.DataFrame()
                        quant_r, quant_d = calculate_quant_risk(ph_1y, index_df, fin_hist_pc)
                        vol_list.append(float(quant_d.get("annual_volatility", np.nan)))
                        beta_list.append(float(quant_d.get("beta", np.nan)))
                    except Exception:
                        continue

                vol_peer = np.nanmean(vol_list) if vol_list else np.nan
                beta_peer = np.nanmean(beta_list) if beta_list else np.nan
                st.write(f"同行业抽样平均：年化波动率约 {vol_peer}，Beta 约 {beta_peer}")
                if "annual_volatility" in qd and pd.notna(qd.get("annual_volatility")) and pd.notna(vol_peer):
                    if float(qd["annual_volatility"]) > float(vol_peer):
                        st.warning("本股波动率高于行业抽样基准。")
                    else:
                        st.success("本股波动率低于行业抽样基准。")

    st.markdown("本页内容仅供投资参考，不构成任何投资建议。")

with st.sidebar:
    st.header("关注组合概览")
    st.caption("以下为当前关注列表的汇总指标。")
    md_col1, md_col2 = st.columns(2)
    md_col1.metric("总市值", f"￥{portfolio_metrics.get('total_market_value', 0.0):,.2f}")
    md_col2.metric("加权综合风险分", wcr_display)
    md_col3, md_col4 = st.columns(2)
    md_col3.metric("组合夏普比率", sharpe_str)
    md_col4.metric("组合Beta(沪深300)", beta_str)
    st.metric("组合最大回撤", f"{portfolio_metrics.get('max_drawdown_pct', None) if portfolio_metrics.get('max_drawdown_pct', None) is not None else 'N/A'}%")

    st.divider()

    # 在页面底部补一个“预警中心”渲染段（保证其在侧边栏底部）
    st.header("预警提示")
    st.caption("按时间由新到旧排列，可展开查看说明。")
    if st.session_state.alerts:
        st.markdown("### 近期提示")
        alerts_sorted = sorted(st.session_state.alerts, key=lambda x: x.get("time", ""), reverse=True)
        for a in alerts_sorted[:50]:
            level = a.get("level", "yellow")
            icon_a = "🔴" if level == "red" else "🟡"
            msg = a.get("message", "")
            with st.expander(f"{icon_a} {a.get('name', a.get('code'))} · {a.get('time','')} · {msg}"):
                detail = a.get("detail", {}) or {}
                if detail:
                    st.write(detail)
                else:
                    st.info("暂无更多说明。")

        if st.button("清空当前提示"):
            st.session_state.alerts = []
            st.rerun()
    else:
        st.info("暂无预警记录。")

