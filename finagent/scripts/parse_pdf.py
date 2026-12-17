#!/usr/bin/env python3
"""年报 PDF → 三大报表 statement JSON（局限 9 的"单份核对"路径）。

用法：
  # 1) 从巨潮下载的年报 PDF 解析出 statement（默认写到 data/statements/）
  python scripts/parse_pdf.py parse --pdf 000661_2024AR.pdf \
      --period 2024A --company 长春高新 --industry 医药生物 \
      --out data/statements/长春高新_2024A.json

  # 2) 解析已抽取的文本（不需要 pypdf，便于离线复核）
  python scripts/parse_pdf.py parse --text report.txt --period 2024A

  # 3) 核对模式：PDF 抽出的科目逐项对比现有 statement（第三方源），
  #    相对误差超阈值即列入差异——这是发现"第三方读数错误"的核心用法
  python scripts/parse_pdf.py crosscheck --pdf 000661_2024AR.pdf \
      --period 2024A --reference data/statements/长春高新_2024A.json \
      --tol 0.01 --report ../.scratch/pdf_crosscheck.json

  # 4) 从巨潮按股票代码 + 报告期自动下载年报 PDF（需联网，标准库 urllib）
  python scripts/parse_pdf.py fetch --code 000661 --year 2024 \
      --out ../.scratch/000661_2024AR.pdf

设计立场：核对而非替代。PDF 解析慢、易受版式影响，不适合全市场回测；
但它是目前唯一能拿到审计级一手数据的路径，用来交叉验证第三方源最合适。
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finagent.models import load_statement  # noqa: E402
from finagent.pdfparse import (  # noqa: E402
    extract_pdf_text,
    parse_annual_report,
    read_text_source,
    write_statement,
)

CNINFO_QUERY = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
CNINFO_STATIC = "https://static.cninfo.com.cn/"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"


def cmd_fetch(a: argparse.Namespace) -> int:
    """按代码 + 年份从巨潮下载年度报告 PDF（标准库，零依赖）。"""
    data = {
        "pageNum": "1",
        "pageSize": "30",
        "column": "szse",
        "tabName": "fulltext",
        "stock": f"{a.code},{a.org_id}" if a.org_id else a.code,
        "searchkey": "",
        "secid": "",
        "plate": "",
        "category": "category_ndbg_szsh",
        "trade": "",
        "seDate": f"{a.year}-01-01~{a.year + 1}-12-31",
        "sortName": "",
        "sortType": "",
        "isHLtitle": "true",
    }
    body = urllib.parse.urlencode(data).encode()
    req = urllib.request.Request(
        CNINFO_QUERY,
        data=body,
        headers={
            "User-Agent": UA,
            "Referer": "http://www.cninfo.com.cn/",
            "Content-Type": "application/x-www-form-urlencoded",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            result = json.loads(r.read().decode())
    except Exception as e:  # noqa: BLE001
        print(f"[错误] 巨潮查询失败：{e}", file=sys.stderr)
        return 2

    anns = result.get("announcements") or []
    # 只要"年度报告"正文，排除"摘要"/"英文"/"更正"/"问询"
    cands = [
        x for x in anns
        if "年度报告" in x.get("announcementTitle", "")
        and "摘要" not in x.get("announcementTitle", "")
        and "英文" not in x.get("announcementTitle", "")
        and "取消" not in x.get("announcementTitle", "")
    ]
    if not cands:
        print(
            f"[错误] 代码 {a.code} 在 {a.year} 年区间未找到年度报告正文。"
            f"（查到 {len(anns)} 条公告，可能只有摘要或需指定 --org-id）",
            file=sys.stderr,
        )
        return 2
    # 按公告时间取最新一份（若有修订版）
    cands.sort(key=lambda x: x.get("announcementTime", 0), reverse=True)
    top = cands[0]
    url = CNINFO_STATIC + top["adjunctUrl"]
    print(f"[下载] {top['announcementTitle']} ← {url}")
    dl_req = urllib.request.Request(url, headers={"User-Agent": UA})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(dl_req, timeout=120) as r, out.open("wb") as f:
            while True:
                chunk = r.read(65536)
                if not chunk:
                    break
                f.write(chunk)
    except Exception as e:  # noqa: BLE001
        print(f"[错误] PDF 下载失败：{e}", file=sys.stderr)
        return 2
    print(f"[ok] 已写入 {out}（{out.stat().st_size:,} 字节）")
    return 0


def cmd_parse(a: argparse.Namespace) -> int:
    if not a.pdf and not a.text:
        print("[错误] 需指定 --pdf 或 --text", file=sys.stderr)
        return 2
    src = a.pdf or a.text
    try:
        if a.pdf:
            text = "\n".join(extract_pdf_text(a.pdf))
        else:
            text = read_text_source(a.text)
        st = parse_annual_report(
            text,
            a.period,
            company=a.company or "",
            industry=a.industry or "",
            strict_precision=not a.allow_compressed,
            require_identity=not a.skip_identity,
        )
    except (RuntimeError, ValueError, FileNotFoundError) as e:
        print(f"[错误] 解析失败：{e}", file=sys.stderr)
        return 2

    out = Path(a.out) if a.out else ROOT / "data" / "statements" / f"{a.company or 'report'}_{a.period}.json"
    write_statement(st, out)
    found = ", ".join(st.meta["tables_found"]) or "无"
    print(f"[ok] 已写入 {out}")
    print(f"     期间={st.period}  科目数={len(st.items)}  识别表={found}")
    print(f"     单位换算={st.meta['detected_unit']} → 元（×{st.meta['unit_scale_to_yuan']:g}）")
    if st.meta.get("identity_diff") is not None:
        print(f"     恒等式差={st.meta['identity_diff']:,.2f} 元")
    # 摘要展示核心科目
    show = ["revenue", "cost_of_sales", "net_profit", "total_assets", "total_liabilities",
            "net_assets", "operating_cash_flow"]
    print("     核心科目（元）：")
    for k in show:
        if k in st.items:
            print(f"       {k:<22} {st.items[k]:>18,.2f}")
    return 0


def cmd_crosscheck(a: argparse.Namespace) -> int:
    """PDF（审计级）逐科目核对现有 statement（第三方源），输出差异清单。"""
    try:
        src = extract_pdf_text(a.pdf) if a.pdf else [read_text_source(a.text)]
        pdf_st = parse_annual_report(
            "\n".join(src), a.period,
            strict_precision=not a.allow_compressed,
            require_identity=not a.skip_identity,
        )
    except (RuntimeError, ValueError, FileNotFoundError) as e:
        print(f"[错误] PDF 解析失败：{e}", file=sys.stderr)
        return 2

    ref = load_statement(a.reference)
    rows: list[dict] = []
    for key in sorted(set(pdf_st.items) | set(ref.items)):
        pv = pdf_st.items.get(key)
        rv = ref.items.get(key)
        if pv is None or rv is None:
            rows.append({"key": key, "pdf": pv, "ref": rv, "rel_diff": None,
                         "status": "缺失"})
            continue
        denom = max(abs(pv), abs(rv), 1.0)
        rel = abs(pv - rv) / denom
        rows.append({
            "key": key,
            "pdf": pv,
            "ref": rv,
            "abs_diff": pv - rv,
            "rel_diff": round(rel, 6),
            "status": "OK" if rel <= a.tol else "差异",
        })

    n_diff = sum(1 for r in rows if r["status"] == "差异")
    n_missing = sum(1 for r in rows if r["status"] == "缺失")
    report = {
        "pdf_source": str(a.pdf or a.text),
        "reference": str(a.reference),
        "period": a.period,
        "tolerance": a.tol,
        "n_pdf_items": len(pdf_st.items),
        "n_ref_items": len(ref.items),
        "n_diff": n_diff,
        "n_missing": n_missing,
        "rows": rows,
    }
    out = Path(a.report) if a.report else ROOT.parent / ".scratch" / "pdf_crosscheck.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{'科目':<22}{'PDF(元)':>18}{'第三方(元)':>18}{'相对差':>10}  状态")
    print("-" * 76)
    for r in rows:
        pv = f"{r['pdf']:,.2f}" if r["pdf"] is not None else "—"
        rv = f"{r['ref']:,.2f}" if r["ref"] is not None else "—"
        rel = f"{r['rel_diff']*100:.3f}%" if r["rel_diff"] is not None else "—"
        print(f"{r['key']:<22}{pv:>18}{rv:>18}{rel:>10}  {r['status']}")
    print(f"\n差异 {n_diff} / 缺失 {n_missing} / 合计 {len(rows)} 项；容差 {a.tol*100:g}%")
    print(f"[ok] 差异报告：{out}")
    return 0


def cmd_dump_text(a: argparse.Namespace) -> int:
    """把 PDF 抽成纯文本，便于离线检查版式 / 喂给 parse --text。"""
    pages = extract_pdf_text(a.pdf)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(pages), encoding="utf-8")
    print(f"[ok] {len(pages)} 页 → {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="parse_pdf", description="年报 PDF → 三大报表抽取与核对")
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="从巨潮下载年报 PDF")
    f.add_argument("--code", required=True, help="6 位证券代码")
    f.add_argument("--year", type=int, required=True, help="报告年份（2024 → 2024 年报）")
    f.add_argument("--org-id", default="", help="巨潮 orgId（纯代码查不到时指定）")
    f.add_argument("--out", required=True)
    f.set_defaults(func=cmd_fetch)

    p = sub.add_parser("parse", help="PDF/文本 → statement JSON")
    p.add_argument("--pdf")
    p.add_argument("--text")
    p.add_argument("--period", required=True, help="期间标签，如 2024A")
    p.add_argument("--company", default="")
    p.add_argument("--industry", default="")
    p.add_argument("--out")
    p.add_argument("--allow-compressed", action="store_true", help="关闭精度断言（不推荐）")
    p.add_argument("--skip-identity", action="store_true", help="跳过资产=负债+权益校验")
    p.set_defaults(func=cmd_parse)

    c = sub.add_parser("crosscheck", help="PDF 核对第三方 statement")
    c.add_argument("--pdf")
    c.add_argument("--text")
    c.add_argument("--period", required=True)
    c.add_argument("--reference", required=True, help="现有 statement JSON")
    c.add_argument("--tol", type=float, default=0.01, help="相对误差容差，默认 1%%")
    c.add_argument("--report")
    c.add_argument("--allow-compressed", action="store_true")
    c.add_argument("--skip-identity", action="store_true")
    c.set_defaults(func=cmd_crosscheck)

    d = sub.add_parser("dump-text", help="PDF → 纯文本（版式检查）")
    d.add_argument("--pdf", required=True)
    d.add_argument("--out", required=True)
    d.set_defaults(func=cmd_dump_text)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
