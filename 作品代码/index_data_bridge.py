"""
为 index.html 静态页提供与 Streamlit 同源的真实行情与风险计算（不依赖 streamlit）。
由 serve_static_app.py 调用。
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data_fetcher import TianDunDataFetcher, normalize_stock_code
from modules.macro_risk import score_environment_bundle
from risk_engine_v2 import (
    calculate_comprehensive_risk,
    calculate_daily_composite_risk_trend,
    calculate_esg_risk_combined,
    calculate_financial_risk,
    calculate_portfolio_metrics,
    calculate_quant_risk,
    calculate_sentiment_daily_risk,
    calculate_supply_chain_risk_simulated,
)


def _last_close_from_hist(hist: pd.DataFrame) -> Optional[float]:
    if hist is None or hist.empty or "close" not in hist.columns:
        return None
    s = pd.to_numeric(hist["close"], errors="coerce").dropna()
    if s.empty:
        return None
    return float(s.iloc[-1])


def _seed_sentiment_daily(news_items: List[Dict]) -> pd.DataFrame:
    pos_kw = ["增长", "上涨", "利好", "突破", "盈利", "订单", "中标", "上调", "增持"]
    neg_kw = ["风险", "下滑", "下跌", "亏损", "处罚", "违规", "诉讼", "减持", "暴雷", "停牌", "污染", "排放", "事故", "造假", "信披"]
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
        raw = (pos_cnt - neg_cnt) / denom
        score = float(np.clip(raw, -1.0, 1.0))
        rows.append({"date": pd.to_datetime(dt), "sentiment_score": score})
    if not rows:
        return pd.DataFrame(columns=["date", "sentiment_score"])
    df = pd.DataFrame(rows).groupby("date", as_index=False)["sentiment_score"].mean()
    return df.sort_values("date").reset_index(drop=True)


def _macro_context(fetcher: TianDunDataFetcher) -> Dict[str, Any]:
    def _g():
        try:
            return fetcher.fetch_global_finance_headlines_em(100) or []
        except Exception:
            return []

    def _c():
        try:
            return fetcher.fetch_economic_calendar_baidu()
        except Exception:
            return None

    def _f():
        try:
            return fetcher.fetch_us_fed_funds_rate_history()
        except Exception:
            return pd.DataFrame()

    with ThreadPoolExecutor(max_workers=3) as ex:
        fg, fc, ff = ex.submit(_g), ex.submit(_c), ex.submit(_f)
        done, not_done = wait({fg, fc, ff}, timeout=14)
        for fut in not_done:
            fut.cancel()

    def _res(fut, default):
        if fut in done and fut.done():
            try:
                return fut.result()
            except Exception:
                return default
        return default

    return {"global": _res(fg, []), "calendar": _res(fc, None), "fed": _res(ff, pd.DataFrame())}


def _pct_from_quote(quote: Dict) -> float:
    for k in ("pct_chg", "涨跌幅", "涨跌", "change_pct", "涨幅"):
        v = quote.get(k)
        if v is None:
            continue
        try:
            if isinstance(v, str):
                v = v.replace("%", "").strip()
            return float(v)
        except (TypeError, ValueError):
            continue
    return 0.0


def _io_bundle(
    fetcher: TianDunDataFetcher,
    code: str,
    spot_df: pd.DataFrame,
    start_date: str,
    end_date: str,
) -> Tuple[Dict, pd.DataFrame, pd.DataFrame, Dict, List[Dict]]:
    quote = fetcher.get_realtime_quote_from_spot(spot_df=spot_df, stock_code=code)
    hist = fetcher.fetch_stock_daily_ohlc(code, start_date=start_date, end_date=end_date, adjust="qfq")
    if quote.get("price") is None:
        lc = _last_close_from_hist(hist if hist is not None else pd.DataFrame())
        if lc is not None:
            quote = dict(quote)
            quote["price"] = lc
            quote["price_source"] = "ohlc_last_close"
    fin_hist = fetcher.fetch_financial_ratio_history(code, max_reports=12)
    fin_latest = fetcher.fetch_latest_financial_metrics(code) or {}
    news_items = fetcher.fetch_stock_news_titles(code, name=str(quote.get("name", code)), days=30) or []
    news_out = [{"date": it.date, "title": it.title, "source": it.source} for it in news_items]
    return quote, hist if hist is not None else pd.DataFrame(), fin_hist if fin_hist is not None else pd.DataFrame(), fin_latest, news_out


def compute_stock_payload(
    code: str,
    fetcher: TianDunDataFetcher,
    spot_df: pd.DataFrame,
    esg_table: pd.DataFrame,
    macro_ctx: Dict[str, Any],
    index_df: pd.DataFrame,
    start_date: str,
    end_date: str,
) -> Dict[str, Any]:
    code = normalize_stock_code(code)
    if not code:
        raise ValueError("无效股票代码")

    quote, hist, fin_hist, fin_latest, news_items = _io_bundle(
        fetcher, code, spot_df, start_date, end_date
    )

    if fin_latest.get("pe_ratio") is None and quote.get("pe_ratio") is not None:
        fin_latest = dict(fin_latest)
        fin_latest["pe_ratio"] = quote.get("pe_ratio")
    if fin_latest.get("pb_ratio") is None and quote.get("pb_ratio") is not None:
        fin_latest = dict(fin_latest)
        fin_latest["pb_ratio"] = quote.get("pb_ratio")

    fin_risk, _ = calculate_financial_risk(fin_latest)
    news_for_model = [{"date": it["date"], "title": it["title"]} for it in news_items]
    esg_row = fetcher.find_esg_hz_row(esg_table, code)
    esg_risk, _, _ = calculate_esg_risk_combined(news_for_model, esg_row)

    industry = str(quote.get("industry", "") or "")
    env_detail = score_environment_bundle(
        news_for_model,
        macro_ctx.get("global") or [],
        macro_ctx.get("calendar"),
        industry=industry,
        stock_name=str(quote.get("name", code) or code),
    )
    env_risk = float(env_detail.get("environment_risk", 50.0))

    sentiment_df_raw = _seed_sentiment_daily(news_for_model)
    sentiment_risk, sentiment_df = calculate_sentiment_daily_risk(sentiment_df_raw)

    supply_risk, _ = calculate_supply_chain_risk_simulated(
        industry=industry,
        stock_name=str(quote.get("name", code)),
        stock_code=code,
    )

    price_1y = hist
    if price_1y is not None and not price_1y.empty and len(price_1y) > 260:
        price_1y = price_1y.tail(260).reset_index(drop=True)

    quant_risk, _ = calculate_quant_risk(
        price_df=price_1y if price_1y is not None else pd.DataFrame(),
        index_df=index_df,
        financial_history=fin_hist,
    )

    comprehensive, comp_detail = calculate_comprehensive_risk(
        financial_risk=fin_risk,
        esg_risk=esg_risk,
        supply_chain_risk=supply_risk,
        sentiment_risk=sentiment_risk,
        quant_risk=quant_risk,
        environment_risk=env_risk,
    )

    trend_df = calculate_daily_composite_risk_trend(
        price_df=hist,
        sentiment_daily_df=sentiment_df,
        financial_risk=fin_risk,
        esg_risk=esg_risk,
        supply_chain_risk=supply_risk,
        environment_risk=env_risk,
    )
    if trend_df is not None and not trend_df.empty and "risk_score" in trend_df.columns:
        trend = [float(x) for x in trend_df["risk_score"].tolist()]
    else:
        trend = [float(comprehensive)] * 30

    pe = fin_latest.get("pe_ratio")
    pb = fin_latest.get("pb_ratio")
    roe = fin_latest.get("roe")
    rev = fin_latest.get("revenue_growth")
    price = quote.get("price")

    display = {
        "code": code,
        "name": str(quote.get("name", code)),
        "sector": industry or "—",
        "price": float(price) if price is not None else 0.0,
        "change": _pct_from_quote(quote),
        "pe": float(pe) if pe is not None else None,
        "pb": float(pb) if pb is not None else None,
        "roe": float(roe) if roe is not None else None,
        "rev": float(rev) if rev is not None else None,
    }

    risk = {
        "fin": float(fin_risk),
        "esg": float(esg_risk),
        "supply": float(supply_risk),
        "sent": float(sentiment_risk),
        "macro": float(env_risk),
        "quant": float(quant_risk),
        "comp": float(comprehensive),
        "trend": trend,
    }

    return {"display": display, "risk": risk, "quote": quote, "hist": hist, "fin_latest": fin_latest}


def compute_batch_for_index(
    codes: List[str],
    fetcher: TianDunDataFetcher,
    holdings: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    一次拉取多只股票，供 index.html 刷新。
    holdings: { code: { shares, cost, virtual? } } 用于组合夏普/Beta（可选）。
    """
    now = datetime.now()
    end_date = now.strftime("%Y%m%d")
    start_date = (now - timedelta(days=420)).strftime("%Y%m%d")

    spot_df = fetcher.fetch_spot_quotes()
    if spot_df is None:
        spot_df = pd.DataFrame()
    esg_table = fetcher.fetch_esg_hz_sina_table()
    if esg_table is None:
        esg_table = pd.DataFrame()
    macro_ctx = _macro_context(fetcher)
    index_df = fetcher.fetch_index_daily(index_symbol="000300", start_date=start_date, end_date=end_date)
    if index_df is None:
        index_df = pd.DataFrame()

    uniq = []
    seen = set()
    for c in codes:
        nc = normalize_stock_code(str(c))
        if nc and nc not in seen:
            seen.add(nc)
            uniq.append(nc)

    stocks_display: List[Dict[str, Any]] = []
    risk_data: Dict[str, Any] = {}
    quotes_map: Dict[str, Dict] = {}
    hist_map: Dict[str, pd.DataFrame] = {}
    errors: Dict[str, str] = {}

    for code in uniq:
        try:
            payload = compute_stock_payload(
                code, fetcher, spot_df, esg_table, macro_ctx, index_df, start_date, end_date
            )
            d = payload["display"]
            if d.get("pe") is None:
                d["pe"] = 0.0
            if d.get("pb") is None:
                d["pb"] = 0.0
            if d.get("roe") is None:
                d["roe"] = 0.0
            if d.get("rev") is None:
                d["rev"] = 0.0
            stocks_display.append(d)
            risk_data[code] = payload["risk"]
            quotes_map[code] = payload["quote"]
            hist_map[code] = payload["hist"]
        except Exception as e:
            errors[code] = str(e)

    portfolio_metrics: Optional[Dict[str, Any]] = None
    if holdings:
        hnorm: Dict[str, Dict] = {}
        for k, v in holdings.items():
            nk = normalize_stock_code(str(k))
            if nk:
                hnorm[nk] = {
                    "shares": float(v.get("shares", 0) or 0),
                    "cost": float(v.get("cost", 0) or 0),
                    "virtual": bool(v.get("virtual", True)),
                }
        idx_ret = pd.Series(dtype=float)
        if index_df is not None and not index_df.empty and "close" in index_df.columns:
            tmp = index_df.copy()
            tmp["date"] = pd.to_datetime(tmp["date"])
            idx_ret = tmp.set_index("date")["close"].pct_change().dropna()
        pm = calculate_portfolio_metrics(hnorm, quotes_map, hist_map, idx_ret, rf_annual=0.02)
        portfolio_metrics = {
            "total_market_value": pm.get("total_market_value"),
            "weighted_composite_risk": pm.get("weighted_composite_risk"),
            "sharpe": pm.get("sharpe"),
            "beta": pm.get("beta"),
            "max_drawdown_pct": pm.get("max_drawdown_pct"),
        }

    return {
        "stocks": stocks_display,
        "riskData": risk_data,
        "errors": errors,
        "portfolio_metrics": portfolio_metrics,
        "as_of": now.isoformat(timespec="seconds"),
    }


def search_spot(spot_df: pd.DataFrame, query: str, limit: int = 25) -> List[Dict[str, str]]:
    q = (query or "").strip()
    if not q or spot_df is None or spot_df.empty:
        return []
    code_col = None
    name_col = None
    for c in ["代码", "code", "股票代码", "证券代码"]:
        if c in spot_df.columns:
            code_col = c
            break
    for c in ["名称", "name", "股票简称", "证券简称"]:
        if c in spot_df.columns:
            name_col = c
            break
    if code_col is None or name_col is None:
        return []
    df = spot_df.copy()
    df["_code"] = df[code_col].astype(str)
    df["_name"] = df[name_col].astype(str)
    m = df[df["_code"].str.contains(q, case=False) | df["_name"].str.contains(q, case=False)]
    out = []
    for _, row in m.head(limit).iterrows():
        out.append({"code": str(row["_code"]).zfill(6)[-6:], "name": str(row["_name"])})
    return out
