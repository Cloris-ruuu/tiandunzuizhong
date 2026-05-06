#!/usr/bin/env python3
"""
同时提供 index.html 静态页与 /api/real/* 真实数据接口。

用法（勿再用 file:// 打开页面，请用本服务访问）：
  cd .../tiandun
  .venv/bin/pip install -r requirements-web.txt
  .venv/bin/python serve_static_app.py

浏览器打开：http://127.0.0.1:8787/index.html?real=1

环境变量（可选）：
  TIANDUN_TUSHARE_TOKEN  - TuShare token；不设则仅依赖 AkShare 等公开源
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

from data_fetcher import TianDunDataFetcher, normalize_stock_code
from index_data_bridge import compute_batch_for_index, search_spot

ROOT = Path(__file__).resolve().parent

_fetcher: Optional[TianDunDataFetcher] = None


def get_fetcher() -> TianDunDataFetcher:
    global _fetcher
    if _fetcher is None:
        _fetcher = TianDunDataFetcher(request_timeout_s=7)
        tok = os.environ.get("TIANDUN_TUSHARE_TOKEN", "").strip()
        if tok:
            _fetcher.set_tushare_token(tok)
    return _fetcher


app = FastAPI(title="天盾静态页 + 真实数据")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class HoldingsEntry(BaseModel):
    shares: float = 0.0
    cost: float = 0.0
    virtual: bool = True


class BatchRequest(BaseModel):
    codes: List[str] = Field(default_factory=list)
    holdings: Optional[Dict[str, HoldingsEntry]] = None


@app.get("/api/real/health")
def health() -> Dict[str, Any]:
    return {"ok": True, "service": "tiandun-static-api"}


@app.get("/api/real/search")
def api_search(q: str = Query("", min_length=1), limit: int = 20) -> Dict[str, Any]:
    f = get_fetcher()
    spot = f.fetch_spot_quotes()
    if spot is None:
        spot = __import__("pandas").DataFrame()
    return {"matches": search_spot(spot, q, limit=limit)}


@app.post("/api/real/batch")
def api_batch(body: BatchRequest) -> Dict[str, Any]:
    if not body.codes:
        raise HTTPException(400, "codes 不能为空")
    f = get_fetcher()
    hold: Optional[Dict[str, Dict[str, Any]]] = None
    if body.holdings:
        hold = {k: v.model_dump() for k, v in body.holdings.items()}
    try:
        return compute_batch_for_index(body.codes, f, holdings=hold)
    except Exception as e:
        raise HTTPException(500, str(e)) from e


app.mount("/", StaticFiles(directory=str(ROOT), html=True), name="site")


def main() -> None:
    # 云平台（Render / Railway 等）会注入 PORT，须监听 0.0.0.0
    port_env = os.environ.get("PORT")
    if port_env:
        host, port = "0.0.0.0", int(port_env)
    else:
        host = os.environ.get("TIANDUN_BIND", "127.0.0.1")
        port = int(os.environ.get("TIANDUN_PORT", "8787"))
    print(f"天盾：http://{host}:{port}/index.html?real=1  （真实数据）")
    print(f"     或 http://{host}:{port}/index.html  （纯本地模拟）")
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
