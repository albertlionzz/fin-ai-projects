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
        st = parse_annual_report(text, "2024A")
        self.assertAlmostEqual(st.get("net_profit"), 2583058408.54)
        self.assertNotAlmostEqual(st.get("net_profit"), 2707513470.35)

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


if __name__ == "__main__":
    unittest.main()
