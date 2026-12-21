"""单元测试：年报 PDF 三表解析（局限 9 单份核对路径）。

零依赖跑：核心解析逻辑不 import pypdf，用已抽取文本 fixture 验证。
    python -m unittest discover -s tests -v

测试分四层：
  1. 文本层：三表切块、单位识别、金额行正则
  2. 映射层：科目别名、归母优先、跨行科目名
  3. 防线层：精度断言、恒等式校验、母公司表隔离
  4. 端到端：真实年报 fixture → 17 科目，数值与东财逐位一致
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finagent.pdfparse import (  # noqa: E402
    _looks_truncated,
    _match_item,
    _normalize_name,
    _to_amount,
    detect_unit_scale,
    parse_annual_report,
    split_table_blocks,
)

FIXTURE = ROOT / "data" / "raw" / "长春高新2024年报_三表摘录.txt"


class TestTextLayer(unittest.TestCase):
    """文本层：切块 / 单位 / 金额。"""

    def test_split_three_tables(self):
        pages = [
            "1、合并资产负债表\n货币资金 100 200\n流动资产合计 300 400",
            "2、母公司资产负债表\n货币资金 9 8",  # 母公司表应隔离
            "3、合并利润表\n一、营业总收入 1000 900",
            "5、合并现金流量表\n经营活动产生的现金流量净额 50 40",
        ]
        blocks = split_table_blocks(pages)
        self.assertIn("货币资金 100 200", blocks["bs"])
        self.assertNotIn("母公司", blocks["bs"])
        self.assertIn("营业总收入", blocks["is"])
        self.assertIn("经营活动产生的现金流量净额", blocks["cf"])

    def test_split_stops_at_next_consolidated_table(self):
        """遇到下一张合并表标题立即停，防止把利润表并进资产负债表块。"""
        pages = ["1、合并资产负债表\n资产总计 100 90\n3、合并利润表\n营业收入 50 40"]
        blocks = split_table_blocks(pages)
        self.assertNotIn("营业收入", blocks["bs"])
        self.assertIn("营业收入", blocks["is"])

    def test_detect_unit_yuan(self):
        scale, label = detect_unit_scale("二、财务报表\n单位：元\n项目 期末余额")
        self.assertEqual(scale, 1.0)
        self.assertEqual(label, "元")

    def test_detect_unit_wanyuan(self):
        scale, label = detect_unit_scale("财务附注中报表的单位为：万元")
        self.assertEqual(scale, 1e4)
        self.assertEqual(label, "万元")

    def test_detect_unit_default(self):
        scale, label = detect_unit_scale("无任何单位标注")
        self.assertEqual(scale, 1.0)
        self.assertIn("默认", label)

    def test_to_amount(self):
        self.assertEqual(_to_amount("13,465,627,318.38"), 13465627318.38)
        self.assertEqual(_to_amount("－81,065,326.31"), -81065326.31)
        self.assertEqual(_to_amount("-3,004.21"), -3004.21)


class TestMappingLayer(unittest.TestCase):
    """映射层：科目别名 / 归母优先 / 跨行名称。"""

    def test_normalize_prefixes(self):
        self.assertEqual(_normalize_name("一、营业总收入"), "营业总收入")
        self.assertEqual(_normalize_name("其中：营业收入"), "营业收入")
        self.assertEqual(_normalize_name("加：营业外收入  "), "营业外收入")
        self.assertEqual(_normalize_name("减：所得税费用"), "所得税费用")
        self.assertEqual(_normalize_name("（一）净利润"), "净利润")
        self.assertEqual(_normalize_name("1.归属于母公司股东的净利润"), "归属于母公司股东的净利润")

    def test_match_alias(self):
        self.assertEqual(_match_item("营业总收入"), ("revenue", 3))
        self.assertEqual(_match_item("存货"), ("inventory", 3))
        self.assertEqual(_match_item("经营活动产生的现金流量净额"), ("operating_cash_flow", 3))

    def test_priority_parent_net_profit(self):
        """归母净利润优先级高于净利润，两者同页时归母胜出。"""
        text = (
            "3、合并利润表\n单位：元\n项目 2024年度 2023年度\n"
            "五、净利润（净亏损以－号填列） 2,707,513,470.35 4,775,817,526.49\n"
            "1.归属于母公司股东的净利润 2,583,058,408.54 4,532,483,532.14\n"
            "一、营业总收入 13,465,627,318.38 14,566,039,611.98\n"
        )
        st = parse_annual_report(text, "2024A", require_identity=False)
        self.assertAlmostEqual(st.get("net_profit"), 2583058408.54)
        self.assertNotAlmostEqual(st.get("net_profit"), 2707513470.35)

    def test_note_reference_column(self):
        """附注索引列（七、54）不能当金额——三一重工 600031 实测踩坑。

        原 bug：'其中：营业成本 七、54 57,216,959 ...' 把附注号 54 当金额，
        营业成本 572 亿读成 5.4 万。附注号是'中文序号+顿号+短号'结构。
        """
        text = (
            "3、合并利润表\n单位：千元\n项目 附注 2024年度 2023年度\n"
            "一、营业总收入  78,383,379 74,018,936\n"
            "其中：营业收入 七、54 77,773,391 73,221,725\n"
            "其中：营业成本 七、54 57,216,959 54,051,053\n"
            "销售费用 七、58 4,439,064 3,970,191\n"
        )
        st = parse_annual_report(text, "2024A", require_identity=False)
        self.assertAlmostEqual(st.get("revenue"), 78383379000.0)   # 千元→元
        self.assertAlmostEqual(st.get("cost_of_sales"), 57216959000.0)
        self.assertAlmostEqual(st.get("selling_expense"), 4439064000.0)
        # 绝不能是附注号 54/58 ×1000
        self.assertNotAlmostEqual(st.get("cost_of_sales"), 54000.0)

    def test_crossline_equity_with_insert(self):
        """跨行 + 插入语科目名：'归属于母公司所有者权益 / （或股东权益）合计 / 数字'。"""
        text = (
            "1、合并资产负债表\n单位：千元\n"
            "资产总计  152,145,076 151,203,358\n"
            "负债合计  79,143,477 82,041,325\n"
            "归属于母公司所有者权益\n（或股东权益）合计 \n 71,953,244 68,029,017\n"
            "所有者权益（或股东权\n益）合计 \n 73,001,599 69,162,033\n"
        )
        st = parse_annual_report(text, "2024A")
        self.assertAlmostEqual(st.get("net_assets"), 71953244000.0)
        self.assertAlmostEqual(st.get("total_equity"), 73001599000.0)
        self.assertEqual(st.meta["identity_diff"], 0.0)  # 79143477+73001599=152145076

    def test_crossline_name(self):
        """长科目名折行：数字在续行末尾，科目名取数字前的全部文字。"""
        text = (
            "3、合并利润表\n单位：元\n"
            "投资收益（损失以－号填\n列） -130,887,532.76 -126,867,732.81\n"
            "一、营业总收入 100 90\n"
        )
        # 投资收益不在映射表，应静默跳过；确认不因跨行而误抓成别的科目
        st = parse_annual_report(text, "2024A", require_identity=False)
        self.assertAlmostEqual(st.get("revenue"), 100.0)
        self.assertNotIn("net_profit", st.items)


class TestDefenseLayer(unittest.TestCase):
    """防线层：精度 / 恒等式 / 母公司隔离。"""

    def test_truncated_detection(self):
        self.assertTrue(_looks_truncated(935000000.0))   # 9.35亿压缩（末尾7个0）
        self.assertTrue(_looks_truncated(820000000.0))   # 8.2亿压缩
        self.assertTrue(_looks_truncated(450000000.00))  # 已知边界：真实整百万也拦，保守防线
        self.assertFalse(_looks_truncated(13465627318.38))  # 完整元值
        self.assertFalse(_looks_truncated(1234567.89))      # 带小数的正常值
        self.assertFalse(_looks_truncated(-130887532.76))

    def test_strict_precision_rejects_compressed(self):
        """开精度断言时，被压缩的营收不入账（避免 auditdog 缺陷回流）。"""
        text = (
            "3、合并利润表\n单位：元\n"
            "一、营业总收入 935,000,000.00 900,000,000.00\n"
        )
        with self.assertRaises(ValueError):  # 无有效科目
            parse_annual_report(text, "2024A", strict_precision=True)
        # 关掉断言后能取到（演示差异，非推荐用法）
        st = parse_annual_report(text, "2024A", strict_precision=False, require_identity=False)
        self.assertAlmostEqual(st.get("revenue"), 935000000.0)

    def test_identity_check_raises(self):
        """资产≠负债+权益时 raise，这是串表/取错列的强信号。"""
        text = (
            "1、合并资产负债表\n单位：元\n"
            "资产总计 1000 900\n负债合计 600 550\n所有者权益合计 300 280\n"
        )
        with self.assertRaises(ValueError) as cm:
            parse_annual_report(text, "2024A", require_identity=True)
        self.assertIn("恒等式不成立", str(cm.exception))

    def test_identity_check_pass(self):
        text = (
            "1、合并资产负债表\n单位：元\n"
            "资产总计 1000 900\n负债合计 600 550\n所有者权益合计 400 350\n"
        )
        st = parse_annual_report(text, "2024A")
        self.assertEqual(st.meta["identity_diff"], 0.0)

    def test_no_items_raises(self):
        with self.assertRaises(ValueError):
            parse_annual_report("这是一段没有任何报表标题的文字", "2024A")

    def test_identity_does_not_silently_skip(self):
        """恒等式关键科目缺失必须 raise，绝不静默跳过——三一重工实测的假数据就是
        因 total_equity 缺失使校验空转，营业成本错成 5.4 万却一路绿灯。"""
        text = (
            "1、合并资产负债表\n单位：元\n"
            "资产总计 1000 900\n"  # 故意只给资产，缺负债/权益
            "3、合并利润表\n单位：元\n一、营业总收入 500 400\n"
        )
        with self.assertRaises(ValueError) as cm:
            parse_annual_report(text, "2024A", require_identity=True)
        self.assertIn("缺失", str(cm.exception))
        # 显式关闭校验时可产出（调用方承担人工复核责任）
        st = parse_annual_report(text, "2024A", require_identity=False)
        self.assertAlmostEqual(st.get("total_assets"), 1000.0)

    def test_unit_scale_wanyuan(self):
        """单位为万元时正确换算到元（本模型 items 统一存元）。"""
        text = (
            "1、合并资产负债表\n单位：万元\n"
            "资产总计 1,000.00 900.00\n负债合计 600.00 550.00\n所有者权益合计 400.00 350.00\n"
        )
        st = parse_annual_report(text, "2024A")
        self.assertAlmostEqual(st.get("total_assets"), 10000000.0)
        self.assertEqual(st.meta["detected_unit"], "万元")


class TestEndToEnd(unittest.TestCase):
    """端到端：真实年报 fixture。数值与东财 F10 逐位一致（调研文档实测）。"""

    @classmethod
    def setUpClass(cls):
        if not FIXTURE.exists():
            raise unittest.SkipTest(f"缺 fixture：{FIXTURE}")
        cls.text = FIXTURE.read_text(encoding="utf-8")
        cls.st = parse_annual_report(cls.text, "2024A", company="长春高新", industry="医药生物")

    def test_all_three_tables_found(self):
        self.assertEqual(self.st.meta["tables_found"], ["bs", "is", "cf"])

    def test_item_count(self):
        self.assertEqual(len(self.st.items), 17)

    def test_key_values_match_eastmoney(self):
        """与东财 F10 实测值逐位一致——审计级一手数据的高精度得到验证。"""
        expected = {
            "revenue": 13465627318.38,
            "cost_of_sales": 1922614260.08,
            "net_profit": 2583058408.54,
            "total_assets": 31051118040.40,
            "total_liabilities": 4948673308.81,
            "net_assets": 22999514866.29,
            "operating_cash_flow": 3104279406.34,
        }
        for k, v in expected.items():
            with self.subTest(key=k):
                self.assertAlmostEqual(self.st.get(k), v, places=2)

    def test_identity_zero_diff(self):
        self.assertEqual(self.st.meta["identity_diff"], 0.0)

    def test_ratios_sensible(self):
        self.assertGreater(self.st.gross_margin(), 80)   # 长春高新高毛利
        self.assertLess(self.st.debt_ratio(), 30)        # 低负债
        self.assertGreater(self.st.ocf_to_profit(), 1.0)  # 经营现金流 > 净利润


class TestEndToEndManufacturing(unittest.TestCase):
    """端到端：三一重工（机械设备，制造业版式）——不同行业验证。

    与长春高新（医药、元单位、无附注列）形成对照：三一是千元单位、
    有附注索引列、多处跨行科目名。跑通证明解析器不是"只适配一家版式"。
    """

    FIXTURE = ROOT / "data" / "raw" / "三一重工2024年报_三表摘录.txt"

    @classmethod
    def setUpClass(cls):
        if not cls.FIXTURE.exists():
            raise unittest.SkipTest(f"缺 fixture：{cls.FIXTURE}")
        cls.st = parse_annual_report(
            cls.FIXTURE.read_text(encoding="utf-8"), "2024A",
            company="三一重工", industry="机械设备",
        )

    def test_thousand_yuan_scale(self):
        self.assertEqual(self.st.meta["detected_unit"], "千元")
        self.assertEqual(self.st.meta["unit_scale_to_yuan"], 1000.0)

    def test_key_values(self):
        """营收/成本与东财 F10 实测逐位一致；归母净利取年报原文（见下）。"""
        expected = {
            "revenue": 78383379000.0,
            "cost_of_sales": 57216959000.0,
            "net_profit": 5975451000.0,   # 年报"归属于母公司股东的净利润"原文
            "total_assets": 152145076000.0,
            "total_liabilities": 79143477000.0,
            "net_assets": 71953244000.0,
            "operating_cash_flow": 14814278000.0,
        }
        for k, v in expected.items():
            with self.subTest(key=k):
                self.assertAlmostEqual(self.st.get(k), v, places=2)

    def test_identity_and_item_count(self):
        self.assertEqual(self.st.meta["identity_diff"], 0.0)
        self.assertEqual(len(self.st.items), 17)
        self.assertEqual(self.st.meta["tables_found"], ["bs", "is", "cf"])

    def test_net_profit_internal_consistency(self):
        """年报内部：归母净利 + 少数股东损益 = 净利润总额。
        5,975,451 + 117,087 = 6,092,538（千元）——证明归母口径取对，
        而非误取合并净利润或东财那个对不上的 5,955,567。
        """
        self.assertAlmostEqual(self.st.get("net_profit"), 5975451000.0)
        self.assertLess(self.st.get("net_profit"), 6092538000.0)  # 小于合并净利润


class TestCrossIndustryBugs(unittest.TestCase):
    """跨行业批量冒烟暴露的版式坑——逐个钉死，防回归。

    覆盖中芯国际 688981（跨表污染）、万科 000002（纯数字附注号 / 括号负数 /
    亏损科目别名）、单位探测锚定。修法均为泛化增强，迁就版式而非某一家。
    """

    def test_pure_numeric_note_ref_takes_last_two_amounts(self):
        """万科纯数字附注号：一行 3 个数（附注号 42 + 本期 + 上期），只取后 2 个。

        旧版 _TRAILING_NUMS_RE 允许最多 3 个数，把附注号 42 当本期 → 营收 42 元。
        """
        from finagent.pdfparse import _line_amounts
        line = "一、营业总收入 42 343,176,440,712.96 465,739,076,702.23"
        amounts, _pos = _line_amounts(line)
        self.assertEqual(amounts[0], 343176440712.96)
        self.assertEqual(amounts[1], 465739076702.23)
        self.assertNotIn(42.0, amounts)

    def test_chinese_note_ref_still_works(self):
        """回归：三一"七、54"中文附注号形态仍正确（上一条修复不能破坏它）。"""
        from finagent.pdfparse import _line_amounts
        line = "其中：营业成本 七、54 57,216,959 54,051,053"
        amounts, _pos = _line_amounts(line)
        self.assertEqual(amounts[0], 57216959.0)
        self.assertEqual(amounts[1], 54051053.0)

    def test_paren_negative_number(self):
        """会计括号负数：(49,478,429,211.96) → -494.78 亿，不能跳到上期正数。"""
        text = (
            "1、合并资产负债表\n单位：元\n"
            "资产总计 1000 900\n负债合计 400 380\n所有者权益合计 600 520\n"
            "3、合并利润表\n单位：元\n"
            "一、营业总收入 100 90\n"
            "归属于母公司股东的净 (亏损) / 利润  (49.50) 12.16\n"
        )
        st = parse_annual_report(text, "2024A", require_identity=False)
        self.assertAlmostEqual(st.get("net_profit"), -49.50)

    def test_loss_alias_maps_parent_first(self):
        """亏损公司"净(亏损)/利润"别名：归母口径优先于合并口径。"""
        text = (
            "1、合并资产负债表\n单位：元\n"
            "资产总计 1000 900\n负债合计 400 380\n所有者权益合计 600 520\n"
            "3、合并利润表\n单位：元\n"
            "四、净 (亏损) / 利润  (48.70) 20.45\n"
            "归属于母公司股东的净 (亏损) / 利润  (49.48) 12.16\n"
        )
        st = parse_annual_report(text, "2024A", require_identity=False)
        self.assertAlmostEqual(st.get("net_profit"), -49.48)

    def test_cross_table_pollution_does_not_override(self):
        """跨表限域：现金流块里的"负债合计"不许覆盖资产负债表块的真值。

        中芯 688981 实测：cf 块吞并附注后，子公司"负债合计 7,565,064"
        曾冲掉 bs 块真值 124,307,508。
        """
        text = (
            "1、合并资产负债表\n单位：千元\n"
            "资产总计 353415296 338463197\n"
            "负债合计 124307508 119992951\n"
            "所有者权益合计 229107788 218470246\n"
            "3、合并利润表\n单位：千元\n"
            "一、营业总收入 57795570 50000000\n"
            "5、合并现金流量表\n单位：千元\n"
            "子公司负债合计 7565064 7000000\n"
            "经营活动产生的现金流量净额 22658629 19000000\n"
        )
        st = parse_annual_report(text, "2024A")
        self.assertAlmostEqual(st.get("total_liabilities"), 124307508000.0)
        self.assertAlmostEqual(st.meta["identity_diff"], 0.0)

    def test_equity_change_table_stops_block(self):
        """停止锚点：合并所有者权益变动表标题必须终止当前块（中芯实测）。"""
        pages = [
            "5、合并现金流量表\n经营活动产生的现金流量净额 50 40",
            "6、合并所有者权益变动表\n一、上年年末余额 225508 102332\n负债合计 999 888",
        ]
        blocks = split_table_blocks(pages)
        self.assertNotIn("负债合计", blocks["cf"])
        self.assertIn("经营活动产生的现金流量净额", blocks["cf"])

    def test_unit_detection_anchors_to_bs_block(self):
        """单位探测锚定报表块：正文混有其他单位标注也不受影响。"""
        text = (
            "管理层讨论\n单位：万元\n某些金额 100 200\n"  # 正文干扰
            "1、合并资产负债表\n单位：元\n"
            "资产总计 1000 900\n负债合计 400 380\n所有者权益合计 600 520\n"
        )
        st = parse_annual_report(text, "2024A")
        self.assertEqual(st.meta["detected_unit"], "元")
        self.assertEqual(st.meta["unit_scale_to_yuan"], 1.0)
        self.assertAlmostEqual(st.get("total_assets"), 1000.0)


class TestEndToEndRealEstate(unittest.TestCase):
    """端到端：万科 A（房地产，亏损年，纯数字附注号 + 括号负数）。

    与医药/机械/半导体/电子对照：万科 2024 归母巨亏 494.78 亿，
    利润表用"净(亏损)/利润"+括号负数+纯数字附注号三重特殊版式。
    """

    FIXTURE = ROOT / "data" / "raw" / "万科A2024年报_三表摘录.txt"

    @classmethod
    def setUpClass(cls):
        if not cls.FIXTURE.exists():
            raise unittest.SkipTest(f"缺 fixture：{cls.FIXTURE}")
        cls.st = parse_annual_report(
            cls.FIXTURE.read_text(encoding="utf-8"), "2024A",
            company="万科A", industry="房地产",
        )

    def test_item_count_and_identity(self):
        self.assertEqual(len(self.st.items), 17)
        # 元值带两位小数，浮点相加有亚分误差（实测 0.00024 元），用容差
        self.assertAlmostEqual(self.st.meta["identity_diff"], 0.0, delta=0.01)
        self.assertEqual(self.st.meta["detected_unit"], "元")

    def test_key_values_match_eastmoney(self):
        """营收/成本/归母净利与东财 F10 实测逐位一致。"""
        self.assertAlmostEqual(self.st.get("revenue"), 343176440712.96, places=2)
        self.assertAlmostEqual(self.st.get("cost_of_sales"), 308264871439.50, places=2)
        self.assertAlmostEqual(self.st.get("net_profit"), -49478429211.96, places=2)

    def test_loss_not_mistaken_for_profit(self):
        """亏损不能被读成正数（括号负数修复的核心断言）。"""
        self.assertLess(self.st.get("net_profit"), 0)
        self.assertAlmostEqual(self.st.get("net_profit"), -49478429211.96, places=2)


class TestFinancialSectorLayout(unittest.TestCase):
    """银行/保险极端版式：合并及公司双口径表、多列金额、特殊单位写法。

    工行 601398 用"合并及公司资产负债表"（本集团/本行两口径），每行 4 个
    金额，目标科目取**第一个**；人寿 601628 用"2024年度合并利润表"（带
    日期前缀、三列金额），也取第一个。两者单位写法"金额单位均为人民币
    百万元"与制造业的"单位：元"不同，须扩展识别。
    """

    def test_table_title_variants(self):
        """严格整行锚点：兼容序号/日期前缀/合并及公司/续表，排除正文误触发。"""
        from finagent.pdfparse import _TABLE_ANCHORS
        for good in [
            "合并资产负债表", "1、合并资产负债表", "合并资产负债表 (续)",
            "合并及公司资产负债表", "2024年12月31日合并资产负债表（续）",
            "2024年度合并利润表", "2024年度合并现金流量表",
        ]:
            with self.subTest(title=good):
                self.assertTrue(any(p.match(good) for p in _TABLE_ANCHORS.values()))
        # 工行附注正文/目录页码不能误触发
        for bad in [
            "子公司少数股东应占的权益在合并资产负债表的股东权益中",
            "合并及公司资产负债表 11 - 12", "某些披露见合并利润表内。",
        ]:
            with self.subTest(title=bad):
                self.assertFalse(any(p.match(bad) for p in _TABLE_ANCHORS.values()))

    def test_first_column_mode_skips_note_number(self):
        """首列模式：4 金额行取第一个带千分位数，跳过纯数字附注号。"""
        from finagent.pdfparse import _line_amounts
        line = "客户贷款及垫款 6  27,613,781   25,386,933   26,789,370   24,618,384"
        amounts, _pos = _line_amounts(line, first_column=True)
        self.assertEqual(amounts, [27613781.0])

    def test_dual_column_statement_identity(self):
        """工行式四列资产负债表的恒等式：本集团本期三科目自洽。"""
        text = (
            "# COLUMN_MODE_FIRST\n合并及公司资产负债表\n金额单位均为人民币百万元\n"
            "本集团 本行\n"
            "资产总计   48,821,746   44,697,079   46,712,722   42,892,234\n"
            "负债合计   44,834,480   40,920,491   42,939,505   39,304,461\n"
            "股东权益合计   3,987,266   3,776,588   3,773,217   3,587,773\n"
        )
        st = parse_annual_report(text, "2024A")
        self.assertEqual(st.meta["detected_unit"], "百万元")
        self.assertAlmostEqual(st.get("total_assets"), 48821746000000.0)
        self.assertAlmostEqual(st.meta["identity_diff"], 0.0)

    def test_parent_equity_alias_no_hijack(self):
        """保险别名：归母"股东权益合计"不能挤掉含少数股东的真值。"""
        text = (
            "# COLUMN_MODE_FIRST\n2024年12月31日合并资产负债表\n金额单位均为人民币百万元\n"
            "资产总计 6,769,546 5,653,727\n"
            "负债合计 6,248,298 5,316,011\n"
            "归属于母公司股东的股东权益合计 509,675 327,784\n"
            "股东权益合计 521,248 337,716\n"
        )
        st = parse_annual_report(text, "2024A")
        self.assertAlmostEqual(st.get("net_assets"), 509675000000.0)   # 归母
        self.assertAlmostEqual(st.meta["identity_diff"], 0.0)          # 用含少数股东真值


class TestEndToEndBank(unittest.TestCase):
    """端到端：工商银行（银行，"合并及公司"双口径表，首列取数，百万元）。"""

    FIXTURE = ROOT / "data" / "raw" / "工商银行2024年报_三表摘录.txt"

    @classmethod
    def setUpClass(cls):
        if not cls.FIXTURE.exists():
            raise unittest.SkipTest(f"缺 fixture：{cls.FIXTURE}")
        cls.st = parse_annual_report(
            cls.FIXTURE.read_text(encoding="utf-8"), "2024A",
            company="工商银行", industry="银行",
        )

    def test_unit_and_identity(self):
        self.assertEqual(self.st.meta["detected_unit"], "百万元")
        self.assertEqual(self.st.meta["unit_scale_to_yuan"], 1e6)
        self.assertAlmostEqual(self.st.meta["identity_diff"], 0.0)
        self.assertEqual(self.st.meta["tables_found"], ["bs", "is", "cf"])

    def test_key_values_match_eastmoney(self):
        """营收/归母/资产/负债与东财 F10 逐位一致。"""
        self.assertAlmostEqual(self.st.get("revenue"), 821803000000.0, places=2)
        self.assertAlmostEqual(self.st.get("net_profit"), 365863000000.0, places=2)
        self.assertAlmostEqual(self.st.get("total_assets"), 48821746000000.0, places=2)
        self.assertAlmostEqual(self.st.get("total_liabilities"), 44834480000000.0, places=2)

    def test_graceful_degradation(self):
        """银行无营业成本/存货——科目少于制造业不是 bug，是合理降级。"""
        self.assertLess(len(self.st.items), 17)
        self.assertNotIn("cost_of_sales", self.st.items)
        self.assertNotIn("inventory", self.st.items)


if __name__ == "__main__":
    unittest.main()
