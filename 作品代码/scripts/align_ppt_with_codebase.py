#!/usr/bin/env python3
"""Rewrite selected slides in the 天盾 pptx to match the real repo (Streamlit, AkShare/TuShare, risk_engine_v2, etc.)."""

from __future__ import annotations

import shutil
from pathlib import Path

from pptx import Presentation
from pptx.shapes.base import BaseShape


ROOT = Path(__file__).resolve().parents[1]
PPTX = ROOT / "天盾——A股多维度投资风险洞察预警系统.pptx"


def _set_tf_lines(tf, lines: list[str]) -> None:
    tf.clear()
    for i, line in enumerate(lines):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = line


def set_shape_lines(shape: BaseShape, lines: list[str]) -> None:
    if not shape.has_text_frame:
        return
    _set_tf_lines(shape.text_frame, lines)


def set_slide_shape(slide, shape_index: int, lines: list[str]) -> None:
    shape = slide.shapes[shape_index]
    set_shape_lines(shape, lines)


def set_slide_group_shape(slide, lines: list[str], *path: int) -> None:
    """Update text in a nested shape (e.g. GroupShape). path = top-level index, then child indices."""
    target = slide.shapes[path[0]]
    for i in path[1:]:
        target = target.shapes[i]
    set_shape_lines(target, lines)


def main() -> None:
    if not PPTX.is_file():
        raise SystemExit(f"Missing: {PPTX}")

    backup = PPTX.with_suffix(".pptx.bak")
    shutil.copy2(PPTX, backup)

    prs = Presentation(str(PPTX))

    # --- Slide 1 (index 0): cover ---
    set_slide_shape(prs.slides[0], 4, ["多维数据融合 · A股持仓风险洞察与可视化"])

    # --- Slide 2: directory tagline ---
    set_slide_shape(prs.slides[1], 30, ["基于 Streamlit 的多维风控演示与可解释展示"])

    # --- Slide 3: chapter one ---
    set_slide_shape(prs.slides[2], 4, ["作品概述 —— 多维度 A 股投资风险洞察与可视化"])
    set_slide_shape(
        prs.slides[2],
        6,
        [
            "在信息过载与波动加剧的环境下，散户往往只看涨跌而难以把财务、舆情、宏观与组合层面串成一条可行动的风险线索。天盾用可复现的数据拉取与统一评分框架，把「分散信息」收敛为「可看的雷达与摘要」。"
        ],
    )

    # --- Slide 5: core features (6 boxes) ---
    set_slide_shape(
        prs.slides[4],
        1,
        ["Streamlit 演示端 | 数据与引擎与仓库代码一致"],
    )
    set_slide_shape(
        prs.slides[4],
        4,
        ["多源数据接入", "AkShare / TuShare：行情与财务；新闻标题与宏观环境评分（macro_risk）"],
    )
    set_slide_shape(
        prs.slides[4],
        7,
        ["多维风险分项", "财务/量化、舆情、ESG、供应链仿真、宏观、情绪（可选）等合成综合分"],
    )
    set_slide_shape(
        prs.slides[4],
        10,
        ["财务与市场量化", "PE/PB/ROE/增速等映射为风险分；波动、回撤、夏普与估值分位"],
    )
    set_slide_shape(
        prs.slides[4],
        13,
        ["ESG 与新闻层", "对标题做 E/S/G 负面关键词加权，并与舆情日度风险联动"],
    )
    set_slide_shape(
        prs.slides[4],
        16,
        ["会话内预警摘要", "侧边栏展示等级变化与提示；随自选持仓与刷新更新（无独立 App）"],
    )
    set_slide_shape(
        prs.slides[4],
        19,
        ["可视化与交互", "Streamlit + Plotly：雷达图、综合走势、组合指标与供应链网络图"],
    )

    # --- Slide 6: innovation ---
    set_slide_shape(prs.slides[5], 3, ["规则量化为主，深度学习可选增强"])
    set_slide_shape(
        prs.slides[5],
        4,
        [
            "核心引擎以可解释的统计与规则映射为主；文本侧可选 FinBERT（见 modules/finbert_sentiment.py），语音侧可选独立依赖包（requirements-voice.txt）。避免「黑盒大杂烩」叙事，答辩可与代码一一对照。"
        ],
    )

    # --- Slide 7: more innovation ---
    set_slide_shape(
        prs.slides[6],
        3,
        ["ESG 与舆情进入同一打分链路", "不是单独 CAPM 补丁，而是与财务/量化等维度一并参与综合风险。"],
    )
    set_slide_shape(
        prs.slides[6],
        6,
        [
            "按持仓与默认观察名单聚合展示；浏览器内即时刷新。如需更强实时推送，可作为后续工程扩展（当前未使用 Flink / 消息队列）。"
        ],
    )
    set_slide_shape(prs.slides[6], 10, ["综合风险加权框架", "calculate_comprehensive_risk 多维度归一与合成"])

    # --- Slide 8: scenarios ---
    set_slide_shape(
        prs.slides[7],
        5,
        [
            "个人投资者自查持仓与行业对比；教学与竞赛演示；机构原型验证（可对接自有数据管线）。"
        ],
    )

    # --- PART 02 问题分析（slides 9–14）：与「可复现 Streamlit + 公开数据源」特色一致 ---
    s9 = prs.slides[8]
    set_slide_shape(s9, 4, ["PART 02 问题分析"])
    set_slide_shape(
        s9,
        6,
        ["问题分析 —— 面向 A 股投资者的「信息整合与可解释风控」"],
    )
    set_slide_shape(
        s9,
        7,
        [
            "公开数据拉取 · 多维分项 + 综合分 · Streamlit 一体演示 · 口径与仓库代码一致"
        ],
    )

    s10 = prs.slides[9]
    set_slide_shape(s10, 0, ["A 股投资者侧：信息整合与风控展示痛点"])
    set_slide_shape(
        s10,
        4,
        [
            "隐喻：只看涨跌或单点指标，像在雾天只盯仪表盘一角；需要把财务、舆情、宏观与组合放在同一视野里判断。"
        ],
    )
    set_slide_shape(
        s10,
        7,
        [
            "工具与视角割裂",
            "行情、资讯、自选列表往往分散在多个入口，缺少「按我的持仓」串起来的统一标尺与对比视图。",
        ],
    )
    set_slide_shape(
        s10,
        10,
        [
            "信息噪声与关键信号淹没",
            "新闻标题、宏观事件与个股基本面难以在一页内结构化呈现，散户易错过与持仓相关的语境线索。",
        ],
    )
    set_slide_shape(
        s10,
        13,
        [
            "组合层与成本门槛",
            "多只股票同时观察时，组合层指标与单券分项应对齐展示；机构终端功能全但重，教学与竞赛更需要可交付、可复现的轻量演示。",
        ],
    )
    set_slide_shape(
        s10,
        15,
        [
            "核心思路：用可复现的数据管线 + 统一评分框架，把分散信息收敛为雷达、趋势、网络图与侧边栏摘要，便于讲解与验证。",
        ],
    )

    s11 = prs.slides[10]
    set_slide_shape(s11, 1, ["现有方案与作品的间隙"])
    set_slide_shape(
        s11,
        2,
        [
            "商业终端或「概念型」材料常见以下问题；天盾以可运行仓库对齐工程现实，突出教学竞赛可答辩性。"
        ],
    )
    set_slide_group_shape(
        s11,
        [
            "重封闭、轻复现：依赖商用接口或不可展示后端，答辩难以逐步对照数据从哪来、分怎么算。",
            "重名词、轻实现：堆砌流式计算、图神经网络等与当前代码不一致的技术标签，易被追问穿帮。",
            "重总分、轻归因：只给「一个数」不展示分项来源，用户难以建立信任与改进路径。",
            "重单点、轻组合：只看 K 线/财务或只看舆情，缺少与持仓权重、组合诊断联动的一体界面。",
            "重训练叙事、轻交付形态：强调千万级私有语料，与课程/竞赛作品的可运行、可开源展示目标脱节。",
        ],
        3,
        0,
    )

    s12p = prs.slides[11]
    set_slide_shape(s12p, 0, ["本作品要解决的痛点问题（与实现一一对应）"])
    set_slide_group_shape(
        s12p,
        [
            "数据与语境碎片化：行情、财务摘要、新闻与宏观信号分散获取；需要在持股场景下快速对齐「结构与事件」而非只看涨跌幅。",
        ],
        1,
        2,
    )
    set_slide_group_shape(
        s12p,
        [
            "关系型风险要「看得见」：上下游与行业传染适合用图来呈现；我们以 NetworkX 仿真供应链网络 + Plotly 可视化 + 分项分切入，避免无图谱数据却硬讲 GNN。",
        ],
        1,
        3,
    )
    set_slide_group_shape(
        s12p,
        [
            "软硬信息要可合成：PE/PB、波动与舆情、ESG 标题事件需进入同一套可追溯链路；risk_engine_v2 提供分项 → 综合分与等级颜色，便于答辩讲清「为什么是这个分」。",
        ],
        1,
        5,
    )
    set_slide_group_shape(
        s12p,
        [
            "演示要可信、可复现：Streamlit 单体应用，`streamlit run app.py` 即可展示；数据经 AkShare/TuShare 等公开接口拉取，slides 与 README/代码口径一致。",
        ],
        1,
        7,
    )

    # --- Slide 13: 整体思路 + 需求 ---
    s12 = prs.slides[12]
    set_slide_shape(
        s12,
        0,
        [
            "解决问题的整体思路",
            "统一拉取 → 多维分项 → 综合分与可视化 → 会话内预警摘要（与 app.py / risk_engine_v2 结构对应）",
        ],
    )
    set_slide_shape(
        s12,
        6,
        [
            "支持行情与财务拉取、新闻与宏观语境、多维分项与综合评分、组合指标与交互图表；预警以页面侧边栏与会话状态呈现。"
        ],
    )
    set_slide_shape(
        s12,
        8,
        [
            "性能以可演示、可复现为优先：交互延迟主要受数据源网络影响；已用缓存减少重复请求。若需准确率/AUC/召回等指标，须基于统一标注集离线评测后写入材料。"
        ],
    )

    # --- Slide 14: 数据说明（问题分析收尾，对齐真实来源） ---
    s13 = prs.slides[13]
    set_slide_shape(s13, 0, ["解决问题的思路：数据基础与可复现性"])
    set_slide_shape(
        s13,
        1,
        [
            "不强调「百万篇私有语料训练」；以公开接口抓取 + 规则/统计引擎为主，答辩可逐步演示从数据到分项的链路。"
        ],
    )
    set_slide_group_shape(s13, ["数据来源与处理方式"], 2, 1)
    set_slide_group_shape(
        s13,
        [
            "行情与财务：AkShare / TuShare；新闻与宏观：fetcher 聚合、macro_risk 环境 bundle；ESG/舆情：标题关键词与事件列表，可选 FinBERT；供应链：仿真关系网络，NetworkX 构图 + Plotly 展示；语音情绪：可选独立依赖（requirements-voice）。"
        ],
        2,
        2,
    )
    set_slide_group_shape(
        s13,
        [
            "上述来源与 risk_engine_v2 各分项、综合分及页面图表一一对应，材料与仓库口径一致。"
        ],
        3,
        1,
    )
    set_slide_group_shape(s13, ["数据 → 特征 → 分项 → 综合 → 可视化"], 3, 2)

    # --- Slide 16: architecture ---
    s15 = prs.slides[15]
    set_slide_shape(s15, 4, ["数据获取层"])
    set_slide_shape(s15, 5, ["AkShare · TuShare · requests"])
    set_slide_shape(
        s15,
        6,
        ["行情、财务、新闻与宏观日历等；TianDunDataFetcher 统一超时与规范化股票代码"],
    )
    # 原稿第三行文本框与第 6 项重复，置空避免版面上重复一段
    set_slide_shape(s15, 7, [" "])
    set_slide_shape(s15, 9, ["特征与语境层"])
    set_slide_shape(s15, 10, ["news_relevance · 可选 FinBERT / 语音"])
    set_slide_shape(
        s15,
        11,
        ["新闻过滤、关键词与可选深度学习情绪分，辅助舆情与 ESG 新闻层"],
    )
    set_slide_shape(s15, 14, ["量化与组合层"])
    set_slide_shape(s15, 15, ["NumPy · Pandas · risk_engine_v2"])
    set_slide_shape(
        s15,
        16,
        ["分项风险、组合市值/权重指标、日度综合走势与等级划分（score_level）"],
    )
    set_slide_shape(s15, 19, ["应用与交互层"])
    set_slide_shape(s15, 20, ["Streamlit（app.py）"])
    set_slide_shape(
        s15,
        21,
        ["页面内拉取、st.cache_resource 缓存、会话状态 alerts；单进程演示部署友好"],
    )
    set_slide_shape(s15, 24, ["供应链仿真"])
    set_slide_shape(s15, 25, ["NetworkX · Plotly"])
    set_slide_shape(
        s15,
        26,
        ["calculate_supply_chain_risk_simulated：仿真关系图可视化，非训练图神经网络"],
    )
    set_slide_shape(s15, 29, ["个性化与默认体验"])
    set_slide_shape(s15, 30, ["自选列表 · 默认 watchlist"])
    set_slide_shape(
        s15,
        31,
        ["默认多板块示例标的，用户可编辑持仓；侧边栏集中看预警与摘要"],
    )
    set_slide_shape(s15, 34, ["可解释展示"])
    set_slide_shape(s15, 35, ["Plotly · Streamlit 组件"])
    set_slide_shape(s15, 36, ["交互图表展示分项贡献与趋势，便于答辩现场讲解"])
    set_slide_shape(
        s15,
        38,
        ["核心价值：可复现数据管线 · 多维分项 + 综合分 · Web 端一体演示"],
    )

    # --- Slide 22: modules ---
    s21 = prs.slides[21]
    set_slide_shape(s21, 6, ["模块说明与数据管线"])
    set_slide_shape(s21, 7, ["文本情绪（可选）"])
    set_slide_shape(s21, 8, ["语音情绪（可选）"])
    set_slide_shape(s21, 9, ["图像理解"])
    set_slide_shape(s21, 10, ["供应链仿真"])
    set_slide_shape(s21, 11, ["量化风险"])
    set_slide_shape(s21, 12, ["风险融合"])
    set_slide_shape(
        s21,
        13,
        [
            "可选 FinBERT：transformers + torch，财经文本情感；不可用则走规则/词典路径（见代码注释与镜像说明）"
        ],
    )
    set_slide_shape(
        s21,
        14,
        ["可选 voice_emotion 模块 + requirements-voice.txt；非答辩必需"],
    )
    set_slide_shape(
        s21,
        15,
        ["当前版本未接入图像/视频理解；可作为未来扩展，不与现有仓库混写"],
    )
    set_slide_shape(
        s21,
        16,
        ["NetworkX 构图 + 仿真边权；Plotly 展示关系网络，无 GraphSAGE 训练流水线"],
    )
    set_slide_shape(
        s21,
        17,
        ["财务指标与行情统计映射为分项分；含组合层指标（如权重、集中度相关）"],
    )
    set_slide_shape(
        s21,
        18,
        ["calculate_comprehensive_risk 将各维度合成综合分，并支持日度趋势曲线"],
    )
    set_slide_shape(
        s21,
        19,
        [
            "说明：仓库以可运行演示为准；大模型仅作可选增强，非默认必装。细节以 modules/ 与 requirements 为准。"
        ],
    )

    # --- Slide 24: backend ---
    set_slide_shape(
        prs.slides[23],
        1,
        [
            "Python 服务端：Streamlit 承载 UI 与调度；数据抓取在 TianDunDataFetcher 中完成，风险计算在 risk_engine_v2 与 modules/ 中完成。无 Spring Boot / Flink / 独立 WebSocket 微服务（若需可后续拆分）。"
        ],
    )

    # --- Slide 25–27: screenshot titles ---
    set_slide_shape(prs.slides[24], 0, ["应用首页与功能导览"])
    set_slide_shape(prs.slides[25], 0, ["组合与个股风险总览"])
    set_slide_shape(prs.slides[26], 0, ["侧边栏预警与摘要"])

    # --- Slide 29: roadmap ---
    s28 = prs.slides[28]
    set_slide_shape(
        s28,
        1,
        ["数据：AkShare/TuShare 行情与财务；新闻与宏观日历；可选扩展更多公告源"],
    )
    set_slide_shape(
        s28,
        2,
        ["架构：Streamlit 单体 + 可选 FinBERT/语音依赖；缓存降低重复请求"],
    )
    set_slide_shape(
        s28,
        3,
        ["功能：默认观察名单、自选持仓、多维雷达、综合趋势、组合指标、供应链仿真图"],
    )
    set_slide_shape(
        s28,
        4,
        ["指标：分项与综合分为可解释规则/统计结果；准确类 KPI 需基于标注集另行评测"],
    )
    set_slide_shape(
        s28,
        5,
        ["扩展：更强 NLP、音频、多市场数据源；异步任务与消息推送"],
    )
    set_slide_shape(
        s28,
        6,
        ["扩展：供应链与产业链 richer 图谱数据，与外部企业库对接"],
    )
    set_slide_shape(
        s28,
        7,
        ["扩展：实时流式计算与用户画像推送（工程化阶段）"],
    )
    set_slide_shape(s28, 8, ["扩展：港美股、基金、固收等资产类别"])

    # --- Slide 30: UI bullets ---
    s29 = prs.slides[29]
    set_slide_shape(
        s29,
        2,
        [
            "• 组合总览：总市值与综合风险",
            "• 持仓表：分项维度与等级颜色",
            "• 组合诊断：夏普、Beta、最大回撤等（与引擎输出一致）",
        ],
    )
    set_slide_shape(
        s29,
        4,
        [
            "• 多维卡片：财务/量化、舆情、ESG、供应链、宏观、情绪等",
            "• 供应链：仿真网络图与分项得分",
            "• 趋势：日度综合风险曲线对照",
        ],
    )

    # --- Slide 31: alerts ---
    s30 = prs.slides[30]
    set_slide_shape(s30, 1, ["浏览器内预警与等级说明（侧边栏）"])
    set_slide_shape(s30, 2, ["与会话状态联动的风险摘要"])
    set_slide_shape(
        s30,
        5,
        ["绿色：整体处于相对可控区间（仍需提示市场风险）"],
    )
    set_slide_shape(
        s30,
        8,
        ["黄色：分项或综合分进入关注区间"],
    )
    set_slide_shape(
        s30,
        11,
        ["红色：综合分高或多项分项显著抬升（现场结合雷达讲解）"],
    )
    set_slide_shape(
        s30,
        13,
        [
            "归因示例：可结合新闻命中关键词、ESG 事件列表与量化分项变化，在演示中口头串讲（避免虚构 App 推送截图）。"
        ],
    )

    # --- Slide 34: ablation ---
    s33 = prs.slides[33]
    set_slide_shape(s33, 0, ["效果说明：分项可解释 + 综合合成"])
    set_slide_shape(s33, 1, ["引擎输出与维度贡献（非竞赛标注集上的固定准确率）"])
    for idx, label in [
        (5, "仅财务/量化分项：基线"),
        (8, "+ 舆情日度：反映情绪与事件密度"),
        (11, "+ ESG 新闻层：监管与环境类标题加权"),
        (14, "+ 宏观环境 bundle：利率/通胀/汇率等语境"),
        (17, "+ 供应链仿真：图结构与仿真传染分项"),
        (20, "+ 综合加权：输出总分与日度趋势"),
    ]:
        set_slide_shape(s33, idx, [label])
    set_slide_shape(
        s33,
        23,
        ["结论：多维分项便于答辩演示「为何得此分」；若需精度对比，应使用统一标注集离线评估。"],
    )

    # --- Slide 35: performance ---
    s34 = prs.slides[34]
    set_slide_shape(
        s34,
        0,
        ["定位说明：可复现演示与教学竞赛作品"],
    )
    set_slide_shape(
        s34,
        2,
        [
            "侧重工程可落地：单仓库 `streamlit run app.py` 即可展示；维度与公式在 risk_engine_v2 与 modules 中可追溯。"
        ],
    )
    set_slide_shape(
        s34,
        6,
        ["响应：交互取决于数据源接口与本机网络；页面内已做缓存降低重复拉取"],
    )
    set_slide_shape(s34, 7, ["天盾 · A 股多维投资风险洞察（演示版）"])

    prs.save(str(PPTX))
    print(f"Updated: {PPTX}")
    print(f"Backup:  {backup}")


if __name__ == "__main__":
    main()
