"""从年报 PDF 抽取三大报表科目（局限 9 的"单份核对"路径）。

设计立场
--------
有限目标：这是**单份核对**工具，不是全市场回测源。它的价值是把审计级
一手数据（巨潮年报 PDF）还原成 finagent 的 statement JSON，用来交叉验证
第三方结构化数据源（auditdog / 东财）读得对不对。定位见 docs/数据源方案调研.md。

与现有链路的关系：
    PDF ──extract_pdf_text()──> 文本 ──parse_annual_report()──> statement JSON
         （可选 pypdf）              （纯标准库，可独立单测）
                                          │
                                          └──> run.py analyze / workpaper

分层的原因和 agents.py 一样：**"PDF→文本"和"文本→科目"必须可分开验证**。
前者是可选依赖、易受库/版本影响；后者是确定性逻辑、必须钉死单测。
任何一层坏了都能单独定位，不会出现"数字错了但不知道是抽取还是解析"。

关键工程约束（都是实测踩出来的）
--------------------------------
1. 中文科目名跨行：pypdf 抽出的表格里，长科目名会折行（"投资收益（损失以
   "－"号填 列） -130,887,532.76 ..."）。解析器先按"行尾两个数字"锚定数值，
   科目名取数字前的全部文字（含上一行的续行），再匹配别名。

2. 口径二义：同一利润表里"净利润 27.07亿"和"归母净利润 25.83亿"同页出现，
   两者都映射到 net_profit。必须**归母优先**（与现有 statement / 东财口径一致），
   否则 ROE、净利率全错。用优先级表覆盖别名表里"同名多现"的情况。

3. 母公司表干扰：年报同时披露合并报表与母公司报表，科目名与数值都相似。
   按"合并 XXX 表"标题切块，遇"母公司 XXX 表"立即停止，绝不跨块取数。

4. 单位与精度：A 股年报主表单位是"元"，金额带两位小数、完整元值
   （13,465,627,318.38）。这是相对 auditdog"9.35亿"的核心优势，必须用
   断言守住——一旦发现金额被压缩成整百万/整千，说明取错列或取错表，直接 raise。

5. 本期 vs 上期：每行两个数，第一列本期、第二列上期（"项目 期末余额 期初余额"
   / "项目 2024年度 2023年度"）。只取第一列。个别行只有一个数（如"应付债券
   450,000,000.00"表示本期有、上期空），仍取第一列，正确。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .models import FinancialStatement

# ---------------------------------------------------------------- 科目映射
# 与 agents.ITEM_ALIASES 同源，但这里额外处理 PDF 年报里的前缀（"一、"、
# "其中："、"加："、"减："、"（一）"、"1."）与括号注释。
#
# key -> (标准 key, 优先级)。优先级高的覆盖低的，解决"净利润 vs 归母净利润"。
# 优先级 3 = 明确归母/合并口径；2 = 标准科目；1 = 次级/汇总口径。
_PDF_ITEMS: dict[str, tuple[str, int]] = {
    # 利润表：归母优先于净利润总额
    "归属于母公司股东的净利润": ("net_profit", 3),
    "归属于母公司所有者的净利润": ("net_profit", 3),
    # 亏损公司标准写法（万科 000002 实测）：科目名插入"(亏损)/"，如
    # "归属于母公司股东的净(亏损)/利润" / "净(亏损)/利润"（归一化去空白后）。
    "归属于母公司股东的净(亏损)/利润": ("net_profit", 3),
    "归属于母公司所有者的净(亏损)/利润": ("net_profit", 3),
    # 工行 601398 跨行写法："净利润归属于" / "母公司股东 365,863 …"。
    # pending 机制拼接后得到明确短语，映射归母口径，不与泛称"母公司股东"冲突。
    "净利润归属于母公司股东": ("net_profit", 3),
    "归母净利润": ("net_profit", 3),
    "净利润": ("net_profit", 2),          # 含少数股东损益，次选
    "净(亏损)/利润": ("net_profit", 2),   # 亏损年合并口径，次选
    "营业总收入": ("revenue", 3),
    "营业收入": ("revenue", 2),
    "主营业务收入": ("revenue", 2),
    "营业成本": ("cost_of_sales", 3),
    "主营业务成本": ("cost_of_sales", 2),
    "销售费用": ("selling_expense", 2),
    "管理费用": ("admin_expense", 2),
    "研发费用": ("rd_expense", 2),
    "财务费用": ("finance_expense", 2),
    # 资产负债表：归母权益优先于所有者权益合计。
    # A 股年报常见"（或股东权益）"插入语（三一重工 600031 实测）：
    # "归属于母公司所有者权益（或股东权益）合计" / "所有者权益（或股东权益）合计"
    "归属于母公司所有者权益（或股东权益）合计": ("net_assets", 3),
    "归属于母公司所有者权益合计": ("net_assets", 3),
    "归属于母公司股东权益合计": ("net_assets", 3),
    # 保险业写法（中国人寿 601628 实测）："归属于母公司股东的股东权益合计"。
    # 必须与"股东权益合计"分开——若缺此别名，子串匹配会把它当 total_equity
    # （归母 509,675 挤掉含少数股东的真值 521,248），恒等式差少数股东权益。
    "归属于母公司股东的股东权益合计": ("net_assets", 3),
    "所有者权益（或股东权益）合计": ("total_equity", 2),
    "所有者权益合计": ("total_equity", 2),
    "股东权益合计": ("total_equity", 2),
    "资产总计": ("total_assets", 3),
    "负债合计": ("total_liabilities", 3),
    "流动资产合计": ("current_assets", 3),
    "流动负债合计": ("current_liabilities", 3),
    "应收账款": ("accounts_receivable", 3),
    "应收票据及应收账款": ("accounts_receivable", 2),
    "存货": ("inventory", 3),
    "商誉": ("goodwill", 3),
    # 现金流量表
    "经营活动产生的现金流量净额": ("operating_cash_flow", 3),
    "经营活动现金流量净额": ("operating_cash_flow", 3),
}

# 每个标准 key 只属于一张表。跨表污染防御（中芯国际 688981 实测）：
# 现金流量表标题后紧跟"合并所有者权益变动表"，不在停止锚点里 → cf 块一路
# 吞到文末，把附注里"子公司负债合计 7,565,064"当成总负债，覆盖了 bs 块的
# 真值 124,307,508。限域后即使某块切分跑飞，别名相同的科目也冲不掉别的表。
_KEY_TABLE: dict[str, str] = {
    "net_assets": "bs", "total_equity": "bs", "total_assets": "bs",
    "total_liabilities": "bs", "current_assets": "bs", "current_liabilities": "bs",
    "accounts_receivable": "bs", "inventory": "bs", "goodwill": "bs",
    "net_profit": "is", "revenue": "is", "cost_of_sales": "is",
    "selling_expense": "is", "admin_expense": "is", "rd_expense": "is",
    "finance_expense": "is",
    "operating_cash_flow": "cf",
}

# 科目行前缀：中文序号、项目符号、"其中/加/减/其中：" 等引导词。
_PREFIX_RE = re.compile(
    r"^\s*(?:[一二三四五六七八九十]+[、.．]|\d+[.．、]|（[一二三四五六七八九十\d]+）|\([一二三四五六七八九十\d]+\)|其中[:：]?|加[:：]?|减[:：]?|其中|其中：)\s*"
)

# 行尾金额：可带千分位与两位小数，允许负号（全角－/— 先归一为 -）。
# 关键：无逗号的纯数字（如 "1000"）必须完整匹配。若写成
# \d{1,3}(?:,\d{3})*，引擎会把 "1000" 只吃掉前三位 "100"——实测踩过。
# 所以用 (带逗号的完整分组 | 纯数字串) 的二选一，纯数字分支 \d+ 吃满。
_AMOUNT_RE = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
# 多口径表首列模式专用：只认带千分位的金额，跳过纯数字行号附注号。
_AMOUNT_WITH_COMMA_RE = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?")
# 行尾金额：最多取 2 个（本期 + 上期）。严格锁死 2 个上限——万科 000002
# 实测一行有 3 个数字（纯数字附注号 42 + 本期 + 上期），若允许 3 个会把附注号
# 当金额。取行尾最后 2 个，附注号（在金额之前）自然被排除。
_TRAILING_NUMS_RE = re.compile(
    r"((?:-?[\d,]+(?:\.\d+)?\s+){0,1}-?[\d,]+(?:\.\d+)?)\s*$"
)
# 会计括号负数：金额本体带千分位和小数点，如 (49,478,429,211.96)。
# 要求括号内至少有一个逗号或小数点，避免误伤科目插入语 "(亏损)" / "(1)"。
_PAREN_NEG_RE = re.compile(r"\(([\d,]+\.\d+|\d{1,3}(?:,\d{3})+)\)")

# 表头单位：认定元/万元，用于精度断言与换算标记（本模型 items 存元）。
# 兼容两种写法："单位：万元" 与年报常见的 "财务附注中报表的单位为：万元"。
# 单位词按长度降序排列，避免 "元" 抢先匹配掉 "万元" 的 "元"。
# 兼容三种写法：
#   "单位：万元"                     （长春高新/三一/万科）
#   "财务附注中报表的单位为：万元"
#   "（除特别注明外，金额单位均为人民币百万元）"（工行/人寿，银行保险年报惯例）
_UNIT_RE = re.compile(
    r"单位\s*(?:均为|为)?\s*[:：]?\s*(人民币)?(亿元|百万元|万元|千元|元)"
)

# 三表标题锚点（合并口径）。严格整行匹配——不能只 search 关键词：
# 工行 601398 附注正文（p218/p255/p318…）反复出现"合并资产负债表"字样，
# 宽松匹配会在 p218 误激活 bs 块吞掉整份附注；目录页也列出"合并及公司
# 资产负债表 11 - 12"（带页码）。整行匹配同时兼容三种标题形态：
#   ① "1、合并资产负债表"（长春高新/三一/万科等）
#   ② "合并及公司资产负债表"（工行，合并+母公司双表，本集团/本行两列）
#   ③ "2024年12月31日合并资产负债表" / "2024年度合并利润表"（人寿）
# 并允许"（续）"续表标题。
def _table_title(table: str) -> re.Pattern[str]:
    return re.compile(
        r"^\s*(?:\d+[、.．]\s*)?"
        r"(?:\d{4}年(?:度|\d{1,2}月\d{1,2}日))?\s*"  # 人寿"2024年度"/"2024年12月31日"
        r"合并(?:及公司)?" + table + r"\s*(?:[（(]续[）)])?\s*$"  # 万科"表 (续)"有空格
    )
_TABLE_ANCHORS = {
    "bs": _table_title("资产负债表"),
    "is": _table_title("利润表"),
    "cf": _table_title("现金流量表"),
}
# 首列模式：这类表每行按"本集团本期/上期（+本行本期/上期）"或"三年"排列，
# 目标科目要取**第一个金额**，不能取行尾两个。工行"合并及公司"表、人寿带
# 日期前缀表都属于此类。识别锚点在标题行上，插入哨兵传给 _parse_block。
_FIRST_COLUMN_HINT = re.compile(r"合并及公司|\d{4}年")
_COLUMN_MODE_MARK = "# COLUMN_MODE_FIRST"
# 遇到母公司表 / 下一张合并表 / 所有者权益变动表的标题就停止当前区块，防止串表。
# 所有者权益变动表必须纳入：中芯国际 688981 现金流量表后紧跟"合并所有者权益
# 变动表"，旧锚点漏掉它 → cf 块吞并整份附注（实测 4841 行），附注里子公司
# "负债合计 7,565,064" 冲掉真值。
_TABLE_STOPS = re.compile(
    r"母公司(资产负债表|利润表|现金流量表|所有者权益变动表)"
    r"|合并(资产负债表|利润表|现金流量表|所有者权益变动表)"
    r"|(?:合并|母公司)?财务报表附注"
)


# ---------------------------------------------------------------- 文本层


def extract_pdf_text(path: str | Path, *, password: str | None = None) -> list[str]:
    """把 PDF 按页抽成文本列表。pypdf 是可选依赖，缺失时给可操作提示。

    分页返回而非拼成一个大字符串：三表定位依赖页码边界，拼接后
    "合并利润表"标题可能和上一页尾部粘连，降低切块可靠性。
    """
    try:
        from pypdf import PdfReader  # type: ignore
    except ImportError as e:  # pragma: no cover - 取决于运行环境是否装了 pypdf
        raise RuntimeError(
            "PDF 文本抽取需要 pypdf。安装：pip install pypdf（纯 Python、零编译）。\n"
            "若只需解析已抽取的文本，直接调用 parse_annual_report() 即可，无需此依赖。"
        ) from e

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"找不到 PDF：{p}")
    reader = PdfReader(str(p))
    if password:
        reader.decrypt(password)
    pages: list[str] = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:  # noqa: BLE001 - 单页损坏不应毁掉整份报告
            pages.append("")
    return pages


def read_text_source(path: str | Path) -> str:
    """读取已抽取的纯文本（.txt）或 PDF，统一返回全文字符串。

    .txt 分支让核心解析无需 pypdf 即可端到端验证——测试与离线复核都走它。
    """
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        return "\n".join(extract_pdf_text(p))
    return p.read_text(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------- 区块切分


def split_table_blocks(pages: list[str]) -> dict[str, str]:
    """按合并三表标题切出三个文本区块。

    实现要点：逐页扫描，找到某张表的标题后开始累积，遇到"母公司 XXX 表"或
    另一张"合并 XXX 表"标题就停止。多页表格自然续接到同一块。
    返回 {bs, is, cf: 文本}，缺表时对应值为空串（由调用方决定是否致命）。
    """
    blocks: dict[str, list[str]] = {k: [] for k in _TABLE_ANCHORS}
    active: str | None = None
    for page in pages:
        lines = page.splitlines()
        for line in lines:
            stripped = line.strip()
            matched_table = None
            for kind, pat in _TABLE_ANCHORS.items():
                if pat.search(stripped):
                    matched_table = kind
                    break
            if matched_table:
                active = matched_table
                # 工行"合并及公司 X 表"/人寿"2024年 X 表"为多口径/多列布局，
                # 每行第一个金额才是本集团本期——插哨兵让 _parse_block 切换取列。
                if _FIRST_COLUMN_HINT.search(stripped):
                    blocks[active].append(_COLUMN_MODE_MARK)
                blocks[active].append(stripped)
                continue
            if active and _TABLE_STOPS.search(stripped):
                active = None
                continue
            if active:
                blocks[active].append(stripped)
    return {k: "\n".join(v) for k, v in blocks.items()}


# ---------------------------------------------------------------- 科目解析


def _normalize_name(raw: str) -> str:
    """去掉序号前缀、空白与全角空格，保留科目本体用于别名匹配。"""
    s = raw.strip()
    # 反复合并换行折叠出的空白（pypdf 折行后会留下多空格）
    s = re.sub(r"\s+", "", s)
    prev = None
    while prev != s:
        prev = s
        s = _PREFIX_RE.sub("", s)
    return s


def _match_item(name: str) -> tuple[str, int] | None:
    """中文科目名 -> (标准 key, 优先级)。先全等，再按别名长度从长到短子串匹配。"""
    norm = _normalize_name(name)
    if norm in _PDF_ITEMS:
        return _PDF_ITEMS[norm]
    best: tuple[str, int] | None = None
    for alias, val in sorted(_PDF_ITEMS.items(), key=lambda kv: len(kv[0]), reverse=True):
        if alias in norm:
            if best is None or val[1] > best[1]:
                best = val
    return best


def _to_amount(s: str) -> float:
    """金额串 -> float。去掉千分位，统一全角负号。"""
    v = s.strip().replace(",", "").replace("－", "-").replace("—", "-")
    return float(v)


def _looks_truncated(amount: float) -> bool:
    """精度断言：识别被圆整到"整百万/整亿"的可疑金额。

    auditdog 这类站点把金额压成"9.35亿"，还原到元是 935,000,000——
    **末尾 7 个 0**，而年报一手元值几乎都带非零尾数（如
    13,465,627,318.38）。特征是：绝对值 ≥1e7、是整数、且以 1e6 为步长
    （末尾 ≥6 个 0）。命中即判为展示层压缩值，拒绝入账，防止精度缺陷回流。

    边界：真实科目偶尔确为整百万（"应付债券 450,000,000.00"）。这类
    与压缩值在数值上无法区分——所以本断言是**保守防线**，宁可漏掉极少数
    真实整数，也不让"9.35亿"污染交叉核对（后者正是要抓的目标）。
    需要放行时用 --allow-compressed 显式关闭，并在报告里标注。
    """
    return (
        abs(amount) >= 1e7
        and amount == int(amount)
        and int(abs(amount)) % 1_000_000 == 0
    )


# 附注索引列：年报表格常在科目名与金额间插一列注释号，形如
#   "其中：营业成本  七、54   57,216,959   54,051,053"
#   "应收账款      十九、1   25,516,530   24,164,729"
# 附注号本身是数字（54 / 1），若按"行尾数字"抓会把附注号当金额——实测
# 三一重工 600031 因此把营业成本 572 亿读成 5.4 万（附注号 54）。必须剔除。
# 特征：中文数字或（数字）后跟顿号/逗号，再跟纯数字，且**无千分位分隔符**。
# 关键约束：顿号后的数字必须是**短号**(1~3 位)且后面不能紧跟数字或逗号——
# 否则 "一、935,000,000.00" 里的 "一、935" 会被当附注号删掉，金额被吃掉首位
# （实测把 9.35 亿读成 0）。真附注号形如 "七、54 " / "十九、1 "，号后是空格。
_NOTE_REF_RE = re.compile(
    r"(?:[一二三四五六七八九十百]+|\d{1,2}|[（(][一二三四五六七八九十百\d]+[）)])\s*[、,，]\s*\d{1,2}(?![\d,])\s*"
)

def _line_amounts(line: str, *, first_column: bool = False) -> tuple[list[float], int]:
    """返回 (行内识别到的金额列表, 第一个金额在清洗后行内的起始位置)。

    两步：①先从行里删掉附注索引号（"七、54"这种），②再用行尾数字正则取
    本期/上期金额。**不用数字位数区分附注号和金额**——年报科目金额也可能
    很小（如每股收益 5.38、小额科目 600），按位数切会误伤。附注号的唯一
    可靠特征是"中文数字/序号 + 顿号 + 数字"这个结构本身。

    first_column=True（工行/人寿多口径表）：取行内**第一个**金额（本集团
    本期），而非行尾两个。这类表每行是"本集团本期 本集团上期 本行本期
    本行上期"或"三年金额"，目标只要第一个。纯数字附注号（工行行号 6）
    用"带千分位的金额优先"跳过——附注号是个位数且无千分位。
    """
    # 用等长空格替换附注号，保证清洗前后位置一一对应——调用方要用 pos 切原始行取科目名
    cleaned = _NOTE_REF_RE.sub(lambda m: " " * len(m.group(0)), line)
    # 会计括号负数（万科 000002 亏损实测）："(49,478,429,211.96)" 表示 -494.78 亿。
    # 若不归一，括号会打断行尾数字连续匹配，导致跳过本期取到上期正数（假盈）。
    # 用等长替换保持位置对齐：左括号位放 '-'，其余字符平移，右括号位补空格。
    def _paren_neg(mm: re.Match[str]) -> str:
        inner = mm.group(1)
        return "-" + inner + " " * (len(mm.group(0)) - len(inner) - 1)
    cleaned = _PAREN_NEG_RE.sub(_paren_neg, cleaned)
    if first_column:
        # 多口径表：取第一个"带千分位"的金额（本集团本期）。千分位是金额
        # 的可靠特征——纯数字附注号（工行行号 6/19）无千分位，被自然跳过。
        # 若某行金额确实无千分位（小额），退回第一个普通数字 token。
        candidates = list(_AMOUNT_WITH_COMMA_RE.finditer(cleaned))
        if not candidates:
            candidates = list(_AMOUNT_RE.finditer(cleaned))
        if not candidates:
            return [], -1
        tok = candidates[0]
        try:
            return [_to_amount(tok.group(0))], tok.start()
        except ValueError:
            return [], -1
    m = _TRAILING_NUMS_RE.search(cleaned)
    if not m:
        return [], -1
    amounts = _AMOUNT_RE.findall(m.group(1))
    vals: list[float] = []
    for a in amounts:
        try:
            vals.append(_to_amount(a))
        except ValueError:
            continue
    return vals, m.start(1)


def _parse_block(
    block: str,
    *,
    unit_scale: float,
    strict_precision: bool,
) -> tuple[dict[str, tuple[float, int]], list[str]]:
    """解析单个报表区块，返回 {key: (值, 优先级)} 与未识别行。

    用优先级字典而非直接覆盖：处理"净利润/归母净利润"同块出现时归母胜出。

    跨行科目名：年报里长科目会折成多行，数字落在最后一行且该行金额前
    没有科目名（"归属于母公司所有者权益 / （或股东权益）合计 / 71,953,244"）。
    做法：累积最近的无金额文字行，遇到"金额前无文字"的行时接上做科目名。
    """
    picked: dict[str, tuple[float, int]] = {}
    unrecognized: list[str] = []
    pending: list[str] = []  # 累积的跨行科目名片段
    first_column = False  # 多口径表（工行/人寿）取首列而非行尾
    for raw in block.splitlines():
        line = raw.strip()
        if line == _COLUMN_MODE_MARK:
            first_column = True
            continue
        if not line or line.startswith("#"):
            continue
        amounts, pos = _line_amounts(line, first_column=first_column)
        if not amounts:
            # 无金额的文字行：可能是跨行科目名，暂存
            if re.search(r"[\u4e00-\u9fff]", line):
                pending.append(line)
            continue

        name_part = line[:pos] if pos >= 0 else ""
        # 剔除科目名尾部的附注号（"营业成本 七、54 " → "营业成本 "）
        name_part = _NOTE_REF_RE.sub(" ", name_part)
        # 剥离行首序号（"1.归属于母公司股东的净利润" → "归属于母公司股东的净利润"）
        name_part = _PREFIX_RE.sub("", name_part.strip())

        first = amounts[0]
        if strict_precision and _looks_truncated(first):
            pending = []
            continue  # 可疑压缩值不当审计数据用

        # 科目名匹配：先试当前行，失败再试"暂存跨行片段 + 当前行"。
        # 年报长科目折行有两种：(a) 数字独占一行（前无文字）；
        # (b) 续行带括号注释如 '以"-"号填列） 5,975,451'（前文字非科目）。
        # 三一重工 600031 归母净利润属 (b)，只看当前行会误取合并净利润。
        hit = _match_item(name_part)
        if hit is None and pending:
            for k in range(len(pending), 0, -1):
                candidate = "".join(pending[-k:]) + name_part
                hit = _match_item(candidate)
                if hit is not None:
                    break
        pending = []
        if hit is None:
            # 普通科目行（货币资金、应付账款…）静默跳过，不污染 unrecognized
            continue
        key, prio = hit
        value = first * unit_scale
        if key not in picked or prio > picked[key][1]:
            picked[key] = (value, prio)
    return picked, unrecognized


def detect_unit_scale(text: str) -> tuple[float, str]:
    """从文本里的"单位：元/万元/…"推断换算到元的系数。

    返回 (scale, unit_label)。本模型 items 统一存**元**，故：
    元=1、万元=1e4、千元=1e3、百万元=1e6、亿元=1e8。
    找不到标注时默认 1（元）——A 股年报主表惯例，且在 docstring 明示此假设。
    """
    m = _UNIT_RE.search(text)
    if not m:
        return 1.0, "元(默认)"
    unit = m.group(2)
    scale = {"元": 1.0, "千元": 1e3, "万元": 1e4, "百万元": 1e6, "亿元": 1e8}[unit]
    return scale, unit


# ---------------------------------------------------------------- 主入口


def parse_annual_report(
    text: str,
    period: str,
    *,
    company: str = "",
    industry: str = "",
    strict_precision: bool = True,
    require_identity: bool = True,
    identity_tolerance: float = 1.0,
) -> FinancialStatement:
    """从年报全文（PDF 抽取文本或 .txt）解析出单期 statement。

    Args:
        text: 年报全文文本（按页拼接）。
        period: 期间标签，形如 "2024A"。
        company/industry: 写进 meta，供 analyze / 基准校准使用。
        strict_precision: 见 _looks_truncated，默认拒绝疑似压缩金额。
        require_identity: 解析出三表关键科目后校验"资产=负债+所有者权益"；
            不满足则 raise（取错列/串表的强信号）。
        identity_tolerance: 恒等式容差（元）。

    Returns:
        FinancialStatement：items 单位为元，与现有 statement JSON 一致。

    Raises:
        ValueError：三表全缺、无有效科目、或恒等式校验失败。
    """
    blocks = split_table_blocks(text.splitlines())
    # 单位探测优先锚定资产负债表块：正文（管理层讨论）里常混有其他单位标注
    # （万科 000002 实测 p11-12"单位：元"、p16"单位：万元"，全文第一个恰好
    # 蒙对；若某年报顺序相反就会差 1 万倍）。报表块开头的"单位：X"才是权威。
    scale, unit_label = detect_unit_scale(blocks.get("bs") or text)

    items: dict[str, float] = {}
    for kind, block in blocks.items():
        if not block:
            continue
        picked, _ = _parse_block(block, unit_scale=scale, strict_precision=strict_precision)
        for key, (value, _prio) in picked.items():
            # 限域：key 只认自己那张表。即使本块切分跑飞吞进附注，别的表名科目
            # 也不许覆盖——中芯国际 688981 的 cf 块吞并附注后，子公司"负债合计"
            # 曾冲掉 bs 块真值（124,307,508 → 7,565,064）。
            if _KEY_TABLE.get(key) != kind:
                continue
            items[key] = value

    if not items:
        raise ValueError(
            "未从年报文本中解析出任何科目。确认文本包含'合并资产负债表/合并利润表/"
            "合并现金流量表'标题，且金额行为'科目名 + 数字'格式。"
        )

    meta: dict[str, Any] = {
        "company": company,
        "unit": "元",
        "industry": industry,
        "source": "巨潮年报 PDF（pypdf 文本抽取 + 确定性表格解析），审计级一手数据",
        "detected_unit": unit_label,
        "unit_scale_to_yuan": scale,
        "tables_found": [k for k, v in blocks.items() if v],
        "n_items": len(items),
    }

    if require_identity:
        ta = items.get("total_assets")
        tl = items.get("total_liabilities")
        te = items.get("total_equity")
        # 关键科目缺任一就 raise——绝不能静默跳过校验。实测三一重工因跨行
        # 科目名解析失败，te 缺失使校验空转，营业成本错成 5.4 万却一路绿灯。
        missing = [k for k, v in (("total_assets", ta), ("total_liabilities", tl),
                                  ("total_equity", te)) if v is None]
        if missing:
            raise ValueError(
                "恒等式校验所需科目缺失：" + "、".join(missing) +
                "。资产负债表可能串到母公司表、或跨行科目名未解析，拒绝输出半成品。"
            )
        diff = abs(ta - (tl + te))  # type: ignore[operator]
        meta["identity_diff"] = diff
        if diff > identity_tolerance:
            raise ValueError(
                "资产负债表恒等式不成立：资产 "
                f"{ta:,.2f} ≠ 负债 {tl:,.2f} + 权益 {te:,.2f}（差 {diff:,.2f} 元）。"
                "可能串到母公司表或取错列，请人工核对。"
            )

    return FinancialStatement(period=period, items=items, meta=meta)


def statement_from_pdf(
    pdf_path: str | Path,
    period: str,
    *,
    company: str = "",
    industry: str = "",
    **kwargs: Any,
) -> FinancialStatement:
    """便捷入口：PDF 文件 -> statement。等价于 extract + parse。"""
    pages = extract_pdf_text(pdf_path)
    return parse_annual_report(
        "\n".join(pages), period, company=company, industry=industry, **kwargs
    )


def write_statement(st: FinancialStatement, path: str | Path) -> Path:
    """把 statement 写成现有 statement JSON 格式，供 run.py analyze 直接消费。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(st.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
    return p
