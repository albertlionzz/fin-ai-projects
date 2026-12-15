#!/usr/bin/env python3
"""从东方财富 F10 三表接口构建 finagent 行业基准簿（数据源替换版）。

为什么单独一个文件
------------------
与 `fetch_benchmarks.py`（auditdog.cn 第三方 AI 抽取）并存，不是替换它：
两者各自产出独立基准簿，通过 `--benchmarks` 指哪个就用哪个。测试的确定性
钉在模拟 fixture 上，auditdog 簿是既有真实产物，本脚本产出 `.em.json`，
三者互不覆盖。

与 auditdog 版的关系（哪些换了、哪些没换）
------------------------------------------
**换了**：三大报表明细的**数值来源**。auditdog 页面只给 3~5 位有效数字
（"20.45亿"），东财 F10 接口给完整元值（如 13465627318.38），且是结构化
报送数据而非站点 LLM 抽取。这解决了局限 9 的"精度"与"AI 抽取不确定性"两半。

**没换**（刻意保持判定口径一致）：
  * 公司清单与概览列：仍来自 auditdog 的 `list_<行业>_pN.html` 缓存，
    由 `enumerate_industry()` 提供。行业分类（申万一级）、ST 排除、等跨距
    抽样因此与原版逐字一致。这些 HTML 已落盘，重跑零网络。
  * 交叉校验：仍用 `cross_check()`，但现在是**跨源**校验——概览列来自
    auditdog、三表值来自东财。实测 8 家偏差 ≤0.02%，比同源校验更有意义。
  * 指标算法：直接复用 `compute_metrics()` / `gross_margin()` / `percentile()`
    / `build_book()`，本文件不重新实现任何指标。
  * 验收闸门：parse_errors / flagged_checks / missing 的统计逻辑照搬。

**没解决**（诚实披露，局限 9 不因本脚本关闭）：
  * 入库不全：688837 信诺维在东财 `OPERATE_COST` 同样是 None（收入与
    auditdog 逐位一致，疑似同一上游），换源不改变覆盖缺口。
  * 非审计数据：东财是第三方再加工层，不是交易所一手 XBRL 实例。

东财接口
--------
  GET https://datacenter-web.eastmoney.com/api/data/v1/get
    reportName=RPT_F10_FINANCE_GINCOME  利润表（203 字段）
    reportName=RPT_F10_FINANCE_GBALANCE  资产负债表（319 字段）
    filter=(SECUCODE="000661.SZ")(REPORT_DATE='2024-12-31')
    source=HSF10  client=PC
  无需 Key、无需第三方包（本机连 requests 都未装，用标准库 urllib）。
  历史覆盖：年报回溯至 2000 年。

字段映射（东财 -> finagent 行 ID）
---------------------------------
  OPERATE_INCOME / OPERATE_COST / TOTAL_OPERATE_INCOME / PARENT_NETPROFIT
  TOTAL_ASSETS / TOTAL_LIABILITIES / ACCOUNTS_RECE / INVENTORY /
  TOTAL_CURRENT_LIAB（=流动负债合计，东财命名无 ILITIES 后缀）

  注意 `TOTAL_OPERATE_COST`（营业总成本，含税金及期间费用）≠ `OPERATE_COST`
  （营业成本），毛利率只能用后者；688837 只有前者，故毛利率不可算，
  这正是"入库不全"的实例，不用前者凑数。

用法
----
  python scripts/fetch_benchmarks_em.py --industries 食品饮料 --limit 12
  python scripts/fetch_benchmarks_em.py --industries 电子,计算机 --delay 1.0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# 复用原版全部指标逻辑与常量，保证判定口径逐字一致
from fetch_benchmarks import (  # noqa: E402
    BS_ROWS,
    IS_ROWS,
    METRIC_DEFINITIONS,
    METRICS,
    REQUEST_GUARD,
    SW_L1,
    USER_AGENT,
    build_book,
    compute_metrics,
    cross_check,
    enumerate_industry,
    excluded_st_codes,
    is_st,
    stride_sample,
)

EM_API = "https://datacenter-web.eastmoney.com/api/data/v1/get"
EM_REFERRER = "https://emweb.eastmoney.com/"

# 东财字段名 -> finagent 行 ID。只映射需要的科目，避免掩蔽口径差异。
EM_TO_ROW = {
    "OPERATE_INCOME": "OPERATE_INCOME",
    "OPERATE_COST": "OPERATE_COST",
    "TOTAL_OPERATE_INCOME": "TOTAL_OPERATE_INCOME",
    "PARENT_NETPROFIT": "PARENT_NETPROFIT",
    "TOTAL_ASSETS": "TOTAL_ASSETS",
    "TOTAL_LIABILITIES": "TOTAL_LIABILITIES",
    "ACCOUNTS_RECE": "ACCOUNTS_RECE",
    "INVENTORY": "INVENTORY",
    "TOTAL_CURRENT_LIAB": "TOTAL_CURRENT_LIAB",
    "TOTAL_CURRENT_ASSETS": "TOTAL_CURRENT_ASSETS",
}
INCOME_FIELDS = {"OPERATE_INCOME", "OPERATE_COST", "TOTAL_OPERATE_INCOME", "PARENT_NETPROFIT"}


# ---------------------------------------------------------------- 工具


def secucode(code: str) -> str:
    """6 位代码 -> 东财 SECUCODE（带市场后缀）。

    沪市 60/68/9 -> SH，深市 00/30/2 -> SZ，北交所 8/4 -> BJ。
    """
    if code.startswith(("60", "68", "9")):
        return code + ".SH"
    if code.startswith(("00", "30", "2")):
        return code + ".SZ"
    return code + ".BJ"


def period_to_date(period: str) -> str:
    """2025AR -> 2025-12-31。非 AR 期（如 2025Q3）按东财报告日期约定展开。"""
    p = period.strip().upper()
    if p.endswith("AR"):
        return f"{p[:-2]}-12-31"
    if p.endswith("Q3"):
        return f"{p[:-2]}-09-30"
    if p.endswith("Q2") or p.endswith("H1"):
        return f"{p[:-2].rstrip('H')}-06-30"
    if p.endswith("Q1"):
        return f"{p[:-2]}-03-31"
    raise ValueError(f"无法识别的报告期：{period!r}")


def fetch_em_json(
    report: str,
    code: str,
    period: str,
    cache_dir: Path,
    delay: float,
    retries: int = 3,
) -> dict:
    """抓一张东财报表，返回字段字典；404/无数据返回空字典。

    JSON 全量落盘缓存（含原始数值类型），改口径重跑零网络。空结果写
    `.empty` 标记，避免每次重跑都再问一遍确实没披露的公司。
    """
    cache = cache_dir / f"em_{code}_{period}_{report}.json"
    empty = cache.with_name(cache.name + ".empty")
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    if empty.exists():
        return {}

    params = {
        "reportName": report,
        "columns": "ALL",
        "filter": f'(SECUCODE="{secucode(code)}")(REPORT_DATE=\'{period_to_date(period)}\')',
        "pageNumber": "1",
        "pageSize": "5",
        "sortColumns": "REPORT_DATE",
        "sortTypes": "-1",
        "source": "HSF10",
        "client": "PC",
    }
    url = EM_API + "?" + urllib.parse.urlencode(params)
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": USER_AGENT, "Referer": EM_REFERRER}
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            data = (payload.get("result") or {}).get("data") or []
            row: dict = data[0] if data else {}
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
            if not row:
                empty.write_text("", encoding="utf-8")
            if delay > 0:
                time.sleep(delay)
            return row
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_err = exc
        time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"东财请求失败（重试 {retries} 次）：{url} -> {last_err}")


def em_rows_to_finagent(row: dict, income: bool) -> dict[str, str]:
    """东财 JSON 数值 -> finagent 行字典（字符串金额）。

    关键：金额转成不带单位压缩的十进制字符串，保持 parse_amount 的输入契约。
    绝不把 TOTAL_OPERATE_COST 当成 OPERATE_COST——口径不同。
    """
    out: dict[str, str] = {}
    for field, rid in EM_TO_ROW.items():
        if (field in INCOME_FIELDS) != income:
            continue
        val = row.get(field)
        if val is None or val == "":
            continue
        if not isinstance(val, (int, float)):
            raise ValueError(f"东财 {field} 非数值型：{val!r}（疑似单位压缩，拒绝入库）")
        out[rid] = f"{float(val):.2f}"
    return out


def fetch_statement_em(
    code: str, period: str, income: bool, cache_dir: Path, delay: float
) -> dict[str, str] | None:
    """抓一张报表并映射成 finagent 行字典。空数据返回 None。"""
    report = (
        "RPT_F10_FINANCE_GINCOME" if income else "RPT_F10_FINANCE_GBALANCE"
    )
    row = fetch_em_json(report, code, period, cache_dir, delay)
    if not row:
        return None
    return em_rows_to_finagent(row, income)


# ---------------------------------------------------------------- 主流程


def crawl_industry_em(
    industry: str,
    companies: list[dict],
    cur: str,
    prev: str,
    raw_dir: Path,
    delay: float,
) -> tuple[list[dict], dict]:
    """逐公司抓两期两表，算指标。统计口径与 auditdog 版一致。"""
    results: list[dict] = []
    stats = {
        "enumerated": len(companies),
        "crawled": 0,
        "missing_statements": [],
        "parse_errors": [],
        "flagged_checks": [],
    }
    for comp in companies:
        code, name = comp["code"], comp["name"]
        rec: dict = {"code": code, "name": name, "status": "ok", "metrics": {}}
        try:
            bs_cur = fetch_statement_em(code, cur, False, raw_dir, delay)
            if bs_cur is None:
                rec["status"] = "missing_statements"
                stats["missing_statements"].append(code)
                results.append(rec)
                continue
            bs_prev = fetch_statement_em(code, prev, False, raw_dir, delay)
            is_cur = fetch_statement_em(code, cur, True, raw_dir, delay)
            is_prev = fetch_statement_em(code, prev, True, raw_dir, delay)
        except (ValueError, RuntimeError) as exc:
            rec["status"] = "error"
            rec["error"] = str(exc)
            stats["parse_errors"].append(code)
            results.append(rec)
            continue

        try:
            metrics = compute_metrics(bs_cur, bs_prev, is_cur, is_prev)
            checks = cross_check(comp["cells"], bs_cur, is_cur)
        except ValueError as exc:
            rec["status"] = "parse_error"
            rec["error"] = str(exc)
            stats["parse_errors"].append(code)
            results.append(rec)
            continue

        rec["metrics"] = metrics
        if not metrics:
            rec["status"] = "no_metrics"
        rec["raw"] = {
            "total_assets": bs_cur.get("TOTAL_ASSETS"),
            "total_liabilities": bs_cur.get("TOTAL_LIABILITIES"),
            "accounts_receivable": bs_cur.get("ACCOUNTS_RECE"),
            "inventory": bs_cur.get("INVENTORY"),
            "revenue": is_cur.get("OPERATE_INCOME"),
            "cost_of_sales": is_cur.get("OPERATE_COST"),
        }
        # 精度断言：所有落库金额必须是从东财数值直出的十进制字符串，
        # 不得含单位压缩（亿/万）——parse_amount 遇到单位是合法输入，
        # 但东财版必须证明自己没走旧口径。
        for k, v in rec["raw"].items():
            if v is not None and any(u in v for u in ("亿", "万", "千")):
                raise ValueError(f"精度断言失败：{code} {k}={v!r} 含单位压缩")
        rec["checks"] = checks
        if any(v > 0.01 for v in checks.values()):
            stats["flagged_checks"].append(code)
        stats["crawled"] += 1
        results.append(rec)
    return results, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="从东方财富 F10 三表接口构建 finagent 行业基准簿（完整元值，非 AI 抽取）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--industries", required=True,
                    help="逗号分隔的行业名（申万一级），或 all")
    ap.add_argument("--cur", default="2025AR")
    ap.add_argument("--prev", default="2024AR")
    ap.add_argument("--limit", type=int, default=0, help="每行业等跨距抽样数，0 全量")
    ap.add_argument("--include-st", action="store_true")
    ap.add_argument("--delay", type=float, default=0.8)
    ap.add_argument("--min-peers", type=int, default=5)
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "benchmarks" / "raw"))
    ap.add_argument("--out", default=str(ROOT / "data" / "benchmarks" / "industry_benchmarks.em.json"))
    ap.add_argument("--report", default=str(ROOT / "data" / "benchmarks" / "build_report_em.json"))
    ap.add_argument("--force", action="store_true",
                    help=f"预估请求数超过 {REQUEST_GUARD} 时强制执行")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if args.industries.strip().lower() == "all":
        industries = list(SW_L1)
    else:
        industries = [s.strip() for s in args.industries.split(",") if s.strip()]
    unknown = [i for i in industries if i not in SW_L1]
    if unknown:
        print(f"[提示] 非申万一级行业（按站点二级行业处理）：{unknown}")

    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 公司清单仍来自 auditdog 的枚举缓存（零网络），保证行业分类与抽样一致
    universe: dict[str, list[dict]] = {}
    for ind in industries:
        comps = enumerate_industry(ind, args.cur, raw_dir, args.delay)
        universe[ind] = comps
        n_st = sum(1 for c in comps if is_st(c["name"]))
        print(f"[枚举] {ind}: {len(comps)} 家（含 ST {n_st} 家）")

    plan: dict[str, list[dict]] = {}
    n_companies = 0
    for ind, comps in universe.items():
        kept = [c for c in comps if args.include_st or not is_st(c["name"])]
        picked = stride_sample(kept, args.limit)
        plan[ind] = picked
        n_companies += len(picked)
    total = n_companies * 4
    print(f"[计划] {n_companies} 家 × 4 请求 = {total} 次东财报表请求")
    if total > REQUEST_GUARD and not args.force:
        print(f"[中止] 预估请求数 {total} 超过 {REQUEST_GUARD}，加 --force 确认", file=sys.stderr)
        return 2
    if args.dry_run:
        for ind, comps in plan.items():
            print(f"  {ind}: {len(comps)} 家 -> {[c['name'] for c in comps[:5]]}")
        return 0

    per_industry: dict[str, list[dict]] = {}
    report_industries: dict[str, dict] = {}
    t0 = time.time()
    done = 0
    for ind, comps in plan.items():
        results, stats = crawl_industry_em(ind, comps, args.cur, args.prev, raw_dir, args.delay)
        per_industry[ind] = results
        report_industries[ind] = {**stats, "excluded_st":
            excluded_st_codes(universe[ind], args.include_st), "companies": {
            c["code"]: c for c in results
        }}
        done += len(comps)
        print(f"[完成] {ind}: {stats['crawled']} 家有数据，"
              f"缺报表 {len(stats['missing_statements'])}，解析异常 {len(stats['parse_errors'])}，"
              f"跨源校验告警 {len(stats['flagged_checks'])}"
              f"（累计 {done}/{total}，{time.time()-t0:.0f}s）")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict | None = None
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            existing = None
    book, detail = build_book(per_industry, args.min_peers, existing)
    # 覆盖 source 说明：标明是东财数值源 + auditdog 清单 + 跨源校验
    book["source"] = (
        "东方财富 F10 三大报表接口（结构化报送数据，完整元值，非站点 AI 抽取）；"
        "公司清单与概览列来自 auditdog.cn 枚举缓存（申万一级），"
        "交叉校验为两源对照。非审计数据，仅作行业参照系。"
        f"本期 {args.cur}/上期 {args.prev}，各行业抓取日期见块内 as_of。"
    )
    for ind, det in detail["industries"].items():
        report_industries[ind]["metrics"] = det["metrics"]
    out_path.write_text(json.dumps(book, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report_path = Path(args.report)
    prev_report: dict = {}
    if report_path.exists():
        try:
            prev_report = json.loads(report_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            prev_report = {}
    prev_inds = prev_report.get("industries") or {}
    if isinstance(prev_inds, dict):
        for ind, body in prev_inds.items():
            if ind not in report_industries and isinstance(body, dict):
                report_industries[ind] = body
    report = {
        "generated_at": date.today().isoformat(),
        "params": {"industries": industries, "cur": args.cur, "prev": args.prev,
                   "limit": args.limit, "include_st": args.include_st,
                   "min_peers": args.min_peers, "source": "eastmoney-f10"},
        "summary": {
            "industries_in_book": len(book["industries"]),
            "companies_in_book": sum(b["n_peers"] for b in book["industries"].values()),
            "requests_this_run": total,
        },
        "industries": report_industries,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    from finagent import load_benchmarks  # noqa: E402

    check = load_benchmarks(out_path)
    print(f"[自检] load_benchmarks 读到 {len(check)} 条基准，行业：{check.industries()}")
    print(f"[产出] {out_path}")
    print(f"[报告] {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
