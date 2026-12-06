"""P1-2 标定工具测试（evals/calibrate_bar.py）：只造尺子的尺子，绝不连真实库。

工具本体对库只读（SQLite mode=ro URI + query_only），对嵌入只调 llm.embed——
本文件全部用**临时库 + 确定性 mock 嵌入**验证，零网络、零真实库访问。
六个用例与任务规格的六条验收线一一对应：
  1. 百分位数学（已知分布 → P50/P99 精确值）；
  2. 维度过滤（旧哈希行/坏 JSON/空嵌入跳过且计数上报）；
  3. 融合分参照列（retriever 同款三项式，权重从 settings 读，不硬编码）；
  4. 零写库（工具跑前后临时库 md5 逐位一致、目录无新文件）；
  5. 样本不足警告路径；
  6. CLI 参数解析 + 全部探针失败/降级等失败路径的非零退出码。

受控向量构造（同 test_p1_fusion 的手工精算思路）：所有向量落在 1024 维空间
的二维子平面 span(e1,e2) 内——vec(angle) = [cos(angle), sin(angle)] + 0…，
两条向量的余弦恒等于 cos(角度差)，可精确断言。mock 嵌入按「文本 → 角度」
映射表给出（未登记文本用 md5 派生角度，同样确定）。
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import sqlite3
import tempfile
import unittest
from unittest import mock

from memagent import settings
from memagent.adapters import llm
from memagent.core.vectors import cosine, hash_embed
from tests._stubs import offline_mode
from memagent.retrieval.retriever import _semantic_evidence_component
from memagent.storage.sqlite_repo import SCHEMA

from evals import calibrate_bar as calib

_DIM = 1024  # bge-m3 维度：mock 嵌入一律按此维构造（≠ EMBED_FALLBACK_DIM，可区分）


def _vec_at(angle: float) -> list[float]:
    """1024 维单位向量，落在 span(e1,e2) 平面：与另一条的余弦 = cos(角度差)。"""
    return [math.cos(angle), math.sin(angle)] + [0.0] * (_DIM - 2)


def _angle_of(text: str, known: dict[str, float]) -> float:
    """mock 嵌入的角度来源：登记过的探针用映射表，其余 md5 派生（确定性）。"""
    if text in known:
        return known[text]
    digest = int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16)
    return (digest % 1000) / 1000.0


class CalibrateBarBase(unittest.TestCase):
    """临时库 + mock 嵌入基座：offline_mode 打底（零网络兜底），再叠 dense mock。"""

    PROBE_ANGLES: dict[str, float] = {}  # 各用例按需登记「探针文本 → 角度」

    def setUp(self):
        self._offline = offline_mode()  # 打底：任何漏网通道也不上网（哈希兜底档）
        self._offline.__enter__()
        # 嵌套 patch（后生效者优先）：mock 成 1024 维确定性稠密嵌入 + cloud 后端档。
        # lambda 延迟读取 self.PROBE_ANGLES：setUp 之后再登记角度也生效
        self._embed = mock.patch.object(
            llm, "embed", side_effect=lambda t: _vec_at(_angle_of(t, self.PROBE_ANGLES)))
        self._embed.__enter__()
        self._backend = mock.patch.object(llm, "embed_backend", return_value="cloud")
        self._backend.__enter__()
        self.tmp = tempfile.mkdtemp()
        self.db = os.path.join(self.tmp, "calib.db")
        conn = sqlite3.connect(self.db)  # 临时库：建表仅发生在 tmp，与真实库无关
        conn.executescript(SCHEMA)
        conn.commit()
        conn.close()

    def tearDown(self):
        self._backend.__exit__(None, None, None)
        self._embed.__exit__(None, None, None)
        self._offline.__exit__(None, None, None)

    # ---------- 种入/运行辅助 ----------
    def _seed(self, table: str, vec: list[float] | str, status: str = "active") -> None:
        """往临时库插一行。vec 传 list（JSON 序列化）或原始字符串（坏 JSON 用）。"""
        conn = sqlite3.connect(self.db)
        try:
            if table == "semantic":
                conn.execute(
                    "INSERT INTO semantic (entity, relation, value, valid_from, embedding, status) "
                    "VALUES (?,?,?,?,?,?)",
                    ("e", "r", "v", "2026-01-01T00:00:00",
                     vec if isinstance(vec, str) else json.dumps(vec), status))
            else:
                conn.execute(
                    "INSERT INTO episodic (summary, created_at, embedding, status) "
                    "VALUES (?,?,?,?)",
                    ("s", "2026-01-01T00:00:00",
                     vec if isinstance(vec, str) else json.dumps(vec), status))
            conn.commit()
        finally:
            conn.close()

    def _run(self, argv: list[str] | None = None) -> tuple[int, str, str]:
        """跑工具 main()，捕获 stdout/stderr。"""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = calib.main(argv)
        return rc, out.getvalue(), err.getvalue()


class TestPercentileMath(CalibrateBarBase):
    """验收 1：构造已知分布，P50/P99 必须精确（线性插值法，numpy 'linear' 同法）。"""

    def test_known_distributions(self):
        # 四点分布手工精算：idx = (n-1)·p/100，落在两点之间线性插值
        vals = [0.10, 0.20, 0.30, 0.40]
        self.assertAlmostEqual(calib.percentile(vals, 50), 0.25, places=9)
        self.assertAlmostEqual(calib.percentile(vals, 75), 0.325, places=9)
        self.assertAlmostEqual(calib.percentile(vals, 90), 0.37, places=9)
        self.assertAlmostEqual(calib.percentile(vals, 95), 0.385, places=9)
        self.assertAlmostEqual(calib.percentile(vals, 99), 0.397, places=9)
        # 整数 1..100：P50 = (50+51)/2 = 50.5；P99 = 99 + 0.01×1 = 99.01
        hundred = [float(v) for v in range(1, 101)]
        self.assertAlmostEqual(calib.percentile(hundred, 50), 50.5, places=9)
        self.assertAlmostEqual(calib.percentile(hundred, 99), 99.01, places=9)
        # 常量分布与单元素：分位恒等于该值（不发散）
        self.assertEqual(calib.percentile([0.5, 0.5, 0.5], 99), 0.5)
        self.assertEqual(calib.percentile([0.42], 99), 0.42)
        # summarize：分位族 + max + 样本数一次给出
        summary = calib.summarize(vals)
        self.assertAlmostEqual(summary["p50"], 0.25, places=9)
        self.assertAlmostEqual(summary["p99"], 0.397, places=9)
        self.assertAlmostEqual(summary["max"], 0.40, places=9)
        self.assertEqual(summary["n"], 4.0)


class TestDimensionFilter(CalibrateBarBase):
    """验收 2：维度不符的行被跳过且计数上报——旧哈希行混入要有明确说明。"""

    def test_mismatched_rows_skipped_and_counted(self):
        # 探针登记角度：PROBES[0]→0.0、PROBES[1]→0.5；可比行角度已知 → 余弦可精算
        self.PROBE_ANGLES = {calib.PROBES[0]: 0.0, calib.PROBES[1]: 0.5}
        row_angles = [0.0, 0.7, 1.4, 2.1, 2.8]
        for angle in row_angles:  # 5 行 1024 维可比嵌入（semantic/episodic 混放）
            self._seed("semantic" if angle < 1.0 else "episodic", _vec_at(angle))
        for _ in range(3):
            self._seed("episodic", hash_embed("旧哈希行", settings.EMBED_FALLBACK_DIM))  # 64 维
        self._seed("semantic", [1.0] + [0.0] * 47)      # 48 维（其他历史模型）
        self._seed("semantic", "not-json{")             # 解析失败
        self._seed("episodic", "[]")                    # 空嵌入
        # 函数级精断言：可比行 = 5 行 1024 维，其余逐类计数
        conn = calib.open_readonly(self.db)
        try:
            rows, stats = calib.load_embeddings(conn, _DIM)
        finally:
            conn.close()
        self.assertEqual(len(rows), 5)
        self.assertEqual(stats["scanned"], 11)
        self.assertEqual(stats["dim_mismatch"], 4)
        self.assertEqual(stats["hash_rows"], 3, "64 维行应被识别为旧哈希兜底行")
        self.assertEqual(stats["dims_skipped"], {48: 1, 64: 3})
        self.assertEqual(stats["bad_json"], 1)
        self.assertEqual(stats["empty"], 1)
        # 样本集精算：探针×可比行的余弦恰为 cos(角度差)，跳过行一个都不混入
        probes = [_vec_at(0.0), _vec_at(0.5)]
        sims = calib.collect_similarities(probes, [v for _, _, v in rows])
        expected = [math.cos(p - r) for p in (0.0, 0.5) for r in row_angles]
        self.assertEqual(len(sims), 10)
        for got, want in zip(sorted(sims), sorted(expected)):
            self.assertAlmostEqual(got, want, places=6)
        # 报告面：跳过计数与旧哈希说明必须出现在输出里。
        # --probes 2：只跑两条已登记角度的探针，样本数才钉在 2×5=10（未登记的
        # 探针走 md5 派生角度，会混入无法手工精算的样本）
        rc, out, _err = self._run(["--db", self.db, "--probes", "2"])
        self.assertEqual(rc, calib.EXIT_OK)
        self.assertIn("维度不符 4 行（48 维→1 行、64 维→3 行）", out)
        self.assertIn("其中 3 行为 64 维旧哈希兜底行（历史遗留，不参与 dense 档分布）", out)
        self.assertIn("空嵌入 1 行；解析失败 1 行", out)
        self.assertIn("样本数        : 10（探针 × 可比行）", out)


class TestFusedReference(CalibrateBarBase):
    """验收 3：融合分参照列 = retriever 同款三项式（conf=1.0、evidence 顶格）。"""

    def test_formula_and_report_column(self):
        # —— 纯数学部分 ——
        # 顶格假设自证：_semantic_evidence_component 大计数必达 log 饱和 1.0
        self.assertAlmostEqual(_semantic_evidence_component(10 ** 9), 1.0, places=9)
        # 期望值在测试里显式按三项式写出（权重从 settings 读，不硬编码数值）：
        # fused = VECTOR_WEIGHT×sim + SEMANTIC_CONF_WEIGHT×1.0 + SEMANTIC_EVIDENCE_WEIGHT×1.0
        for sim in (0.0, 0.5, 0.77):
            expected = (settings.VECTOR_WEIGHT * sim
                        + settings.SEMANTIC_CONF_WEIGHT * 1.0
                        + settings.SEMANTIC_EVIDENCE_WEIGHT * 1.0)
            self.assertAlmostEqual(calib.fused_reference(sim), expected, places=9)
        # 换算对分位可交换（仿射变换与线性插值可交换）：融合分布 P99 ==
        # 融合换算(余弦分布 P99)——报告里两列同位对齐的数学依据
        sims = [0.01 * i for i in range(1, 51)]
        fused_dist = [calib.fused_reference(s) for s in sims]
        self.assertAlmostEqual(calib.summarize(fused_dist)["p99"],
                               calib.fused_reference(calib.summarize(sims)["p99"]),
                               places=9)
        # —— 报告接线部分 ——
        # 25 行同角度可比嵌入 + 单探针（--probes 1）：全部样本余弦同为 cos(0.8)，
        # 分位即该值，两列建议值可手工精算
        for _ in range(25):
            self._seed("semantic", _vec_at(0.8))
        self.PROBE_ANGLES = {calib.PROBES[0]: 0.0}
        rc, out, _err = self._run(["--db", self.db, "--probes", "1"])
        self.assertEqual(rc, calib.EXIT_OK)
        sim = math.cos(0.8)
        suggested = round(sim * calib.SUGGEST_FACTOR, 2)                    # 0.73
        fused = (settings.VECTOR_WEIGHT * sim + settings.SEMANTIC_CONF_WEIGHT
                 + settings.SEMANTIC_EVIDENCE_WEIGHT)
        suggested_fused = round(fused * calib.SUGGEST_FACTOR, 2)            # 0.75
        self.assertIn(f"建议阈值（余弦 P99 × {calib.SUGGEST_FACTOR}，保留两位）  = {suggested}",
                      out)
        self.assertIn(f"融合分参照 P99 × {calib.SUGGEST_FACTOR} = {suggested_fused}", out)
        # 表格里余弦列与融合分参照列并排（保留 4 位）
        self.assertIn(f"{sim:.4f}", out)
        self.assertIn(f"{fused:.4f}", out)


class TestZeroDbWrites(CalibrateBarBase):
    """验收 4：跑完工具前后临时库 md5 逐位一致，目录无新增文件（零写库）。"""

    def test_md5_unchanged_and_no_side_files(self):
        for angle in (0.3, 0.9, 1.7, 2.4, 3.1):  # 少量可比行 + 混入旧哈希行
            self._seed("semantic", _vec_at(angle))
        self._seed("episodic", hash_embed("legacy", settings.EMBED_FALLBACK_DIM))

        def _snapshot() -> tuple[str, list[str]]:
            with open(self.db, "rb") as f:
                digest = hashlib.md5(f.read()).hexdigest()
            return digest, sorted(os.listdir(self.tmp))

        before = _snapshot()
        rc, _out, _err = self._run(["--db", self.db])
        self.assertEqual(rc, calib.EXIT_OK)
        self.assertEqual(_snapshot(), before,
                         "只读承诺被破坏：库文件 md5 或目录内容发生了变化")
        # 连 meta 审计行数也不许变（md5 已覆盖，这里再显式断言一次表级口径）
        conn = sqlite3.connect(self.db)
        try:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM meta").fetchone()[0], 0)
        finally:
            conn.close()


class TestInsufficientRowsWarning(CalibrateBarBase):
    """验收 5：可比行 < MIN_ROWS 时明确警告「样本不足，建议值仅供参考」。"""

    def test_warning_below_min_rows(self):
        self.assertLess(3, calib.MIN_ROWS)
        for angle in (0.4, 1.2, 2.0):
            self._seed("episodic", _vec_at(angle))
        rc, out, _err = self._run(["--db", self.db])
        self.assertEqual(rc, calib.EXIT_OK, "样本不足是警告不是错误：仍应成功出报告")
        self.assertIn(f"⚠ 样本不足：可比嵌入行仅 3 行（< {calib.MIN_ROWS}）", out)
        self.assertIn("建议值仅供参考", out)


class TestCliAndFailures(CalibrateBarBase):
    """验收 6：--db/--probes 解析（无 --seed：全程无随机性）+ 失败路径非零退出。"""

    def test_cli_args_and_failure_paths(self):
        # —— 参数解析 ——
        # 缺省：--db 默认 settings.DB_PATH（常量级断言，不触文件）
        args = calib.parse_args([])
        self.assertEqual(args.db, settings.DB_PATH)
        self.assertIsNone(args.probes)
        self.assertEqual(calib.parse_args(["--db", "x.db", "--probes", "3"]).probes, 3)
        # 无 --seed：工具全程无随机性（探针硬编码），未知参数必须被 argparse 拒绝
        with self.assertRaises(SystemExit):
            calib.parse_args(["--seed", "1"])
        # --probes 截断：输出标明「取前 N/内置总数」
        for angle in (0.2, 1.0, 1.8, 2.6, 3.4):  # 够 5 行可比，避免样本不足干扰
            self._seed("semantic", _vec_at(angle))
        rc, out, _err = self._run(["--db", self.db, "--probes", "2"])
        self.assertEqual(rc, calib.EXIT_OK)
        self.assertIn("探针          : 2/2 成功（内置共 14 条，本次取前 2 条）", out)
        # —— 失败路径（诚实退出，绝不降级标定）——
        # --probes 0：非法
        with contextlib.redirect_stderr(io.StringIO()) as err0:
            rc0 = calib.main(["--db", self.db, "--probes", "0"])
        self.assertEqual(rc0, calib.EXIT_PROBE_FAIL)
        self.assertIn("--probes 必须 ≥ 1", err0.getvalue())
        # 全部探针嵌入异常（网络不可用等）
        with mock.patch.object(llm, "embed", side_effect=RuntimeError("网络不可用")):
            with contextlib.redirect_stderr(io.StringIO()) as err1:
                rc1 = calib.main(["--db", self.db])
        self.assertEqual(rc1, calib.EXIT_PROBE_FAIL)
        self.assertIn("全部探针嵌入失败或降级为哈希兜底", err1.getvalue())
        # 全部探针降级 64 维哈希兜底——llm.embed 网络失败时的静默降级，
        # 对 dense 标定等同失败，绝不冒充 dense 分布
        with mock.patch.object(llm, "embed",
                               side_effect=lambda t: hash_embed(t, settings.EMBED_FALLBACK_DIM)):
            with contextlib.redirect_stderr(io.StringIO()) as err2:
                rc2 = calib.main(["--db", self.db])
        self.assertEqual(rc2, calib.EXIT_PROBE_FAIL)
        self.assertIn("降级", err2.getvalue())
        # 探针可用但库内只有 64 维旧行：维度全不符 → 无可比样本（用全新空库，
        # 与上面种过可比行的库隔离）
        db2 = os.path.join(self.tmp, "legacy_only.db")
        conn2 = sqlite3.connect(db2)
        conn2.executescript(SCHEMA)
        conn2.commit()
        conn2.close()
        conn2 = sqlite3.connect(db2)
        conn2.execute(
            "INSERT INTO semantic (entity, relation, value, valid_from, embedding, status) "
            "VALUES ('e','r','v','2026-01-01T00:00:00',?,'active')",
            (json.dumps(hash_embed("old", settings.EMBED_FALLBACK_DIM)),))
        conn2.commit()
        conn2.close()
        with contextlib.redirect_stderr(io.StringIO()) as err3:
            rc3 = calib.main(["--db", db2, "--probes", "1"])
        self.assertEqual(rc3, calib.EXIT_NO_SAMPLES)
        self.assertIn("没有与探针同维", err3.getvalue())
        # 库文件缺失：报错退出且绝不创建文件
        missing = os.path.join(self.tmp, "absent.db")
        with contextlib.redirect_stderr(io.StringIO()) as err4:
            rc4 = calib.main(["--db", missing])
        self.assertNotEqual(rc4, calib.EXIT_OK)
        self.assertIn("数据库不存在", err4.getvalue())
        self.assertFalse(os.path.exists(missing), "只读打开绝不创建缺失的库文件")


if __name__ == "__main__":
    unittest.main()
