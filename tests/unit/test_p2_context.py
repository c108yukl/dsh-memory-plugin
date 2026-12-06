"""P2-2 语义记忆条件上下文（validity_context，认识论上下文）测试：存储/抽取/展示三段。

动机（修整方案 P2-2，外部断裂 4）：记忆此前只有「有效 / 被全盘取代」两态，表达不了
「未配置异地备份时雨云不可靠，但搭配 S3 备份时雨云可用」的条件分支。本任务给语义
事实加条件上下文 JSON，规范键 {"preconditions": [str...], "environment": [str...],
"expires_if": str}；空串 = 无条件限定，永久有效。

红线对应（不可违背的既有决策）：
  - 宁缺勿造：只有 LLM 主抽取通道在原文确有条件表述时产出，且必须过
    normalize_validity_context 白名单才允许入库；显式声明（EXPLICIT_TYPES）、
    离线规则（绿色类型 + 关键词兜底）、巩固蒸馏一律空串——用户原话没有的
    上下文不虚构；注入过滤暂缓（真实数据没积累，无数据的过滤器只会误杀）；
  - 无 vc 的事实（绝大多数）渲染输出逐字符不变（专项对照断言）。

全部离线确定性（tests/__init__ 包级已 mock LLM 三通道；LLM 抽取用例内
mock.patch.object(llm, ...) 按需覆盖，后打的补丁优先）。
"""
from __future__ import annotations

import contextlib
import io
import sqlite3
import tempfile
import unittest
from unittest import mock

from memagent import settings
from memagent.adapters import llm
from memagent.consolidation.conflict_resolver import store_fact_with_conflict_check
from memagent.core import Event, SemanticFact
from memagent.core.vectors import hash_embed
from memagent.encoding.entity_resolver import resolve_fact
from memagent.encoding.prompts import FACT_EXTRACT_PROMPT
from memagent.encoding.semantic_extractor import (
    extract_semantic_facts,
    normalize_validity_context,
)
from memagent.retrieval import build_context, retrieve
from memagent.retrieval.ranker import format_validity_context, inject_provenance, provenance_suffix
from memagent.storage import SqliteStore
from main import _build_parser, cmd_history, cmd_inspect  # noqa: E402（CLI 入口在仓库根）

VC_JSON = '{"expires_if":"配置S3备份后","preconditions":["未配置异地备份"]}'


class TestValidityContextWhitelist(unittest.TestCase):
    """normalize_validity_context 白名单守门：LLM 产出过本关才允许入库。"""

    def test_normalize_whitelist(self):
        # 合法输入：紧凑 JSON、排序键、ensure_ascii=False（中文原样）
        got = normalize_validity_context({"preconditions": ["未配置异地备份"],
                                          "environment": ["家庭NAS"],
                                          "expires_if": "配置S3备份后"})
        self.assertEqual(got, '{"environment":["家庭NAS"],'
                              '"expires_if":"配置S3备份后",'
                              '"preconditions":["未配置异地备份"]}')
        # 字符串输入（LLM 偶发把对象包成字符串）：能解析就照常规范化
        self.assertEqual(normalize_validity_context('{"preconditions": ["配了S3"]}'),
                         '{"preconditions":["配了S3"]}')
        # 未知键丢弃；列表里非 str 元素剔除、空白项剔除；expires_if 非字符串丢该键
        self.assertEqual(normalize_validity_context({"preconditions": ["a", 3, "", "b "],
                                                     "environment": "not-a-list",
                                                     "expires_if": ["bad"],
                                                     "mood": "焦虑"}),
                         '{"preconditions":["a","b"]}')
        # 类型不对丢该键、全空 -> ""；垃圾输入/解析异常 -> ""（宁缺勿造，绝不带病入库）
        for bad in ({}, {"preconditions": []}, {"preconditions": ["  "], "expires_if": "   "},
                    None, 42, 3.14, True, "不是JSON", "[]", '["a"]', b"\xff\xfe"):
            with self.subTest(bad=bad):
                self.assertEqual(normalize_validity_context(bad), "")


# P2-2 前的 semantic 表结构（无 validity_context 列），用于旧库自动补列测试
# （照抄 test_core.py TestSourceColumn 的旧库构造方式）
_LEGACY_SEMANTIC_DDL = """
CREATE TABLE semantic (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity TEXT NOT NULL,
    relation TEXT NOT NULL,
    value TEXT NOT NULL,
    confidence REAL DEFAULT 0,
    valid_from TEXT NOT NULL,
    valid_to TEXT DEFAULT '',
    conflict_note TEXT DEFAULT '',
    embedding TEXT DEFAULT '[]',
    status TEXT DEFAULT 'active',
    raw_entity TEXT DEFAULT '',
    raw_value TEXT DEFAULT '',
    superseded_by INTEGER DEFAULT 0,
    evidence_count INTEGER DEFAULT 1,
    source_event_ids TEXT DEFAULT '[]',
    hit_count INTEGER DEFAULT 0
);
"""


class TestValidityContextStorage(unittest.TestCase):
    """存储三件套：round-trip 不丢、旧库幂等加列、无 vc 缺省空串。"""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(self.tmp + "/t.db")

    def tearDown(self):
        self.store.close()

    def test_roundtrip_add_get_update_preserves_vc(self):
        # add -> get -> update（同键续证 = update）带 validity_context 不丢；
        # 空 vc 来值不得抹掉既有条件（防御式，同 P0-4 source 写法）；新 vc 覆盖旧 vc
        fact = SemanticFact(entity="雨云", relation="可靠性", value="未配置异地备份时不可靠",
                            confidence=0.9, validity_context=VC_JSON)
        fid, created = self.store.semantic.upsert(fact)
        self.assertTrue(created)
        self.assertEqual(self.store.semantic.get(fid).validity_context, VC_JSON)
        fact2 = SemanticFact(entity="雨云", relation="可靠性", value="未配置异地备份时不可靠",
                             confidence=0.9, validity_context=VC_JSON)
        self.store.semantic.upsert(fact2)  # 同键续证（renew 分支）
        self.assertEqual(self.store.semantic.get(fid).validity_context, VC_JSON)
        no_vc = SemanticFact(entity="雨云", relation="可靠性", value="未配置异地备份时不可靠",
                             confidence=0.9)
        self.store.semantic.upsert(no_vc)  # 空 vc 续证：不抹掉
        self.assertEqual(self.store.semantic.get(fid).validity_context, VC_JSON)
        updated = SemanticFact(entity="雨云", relation="可靠性", value="未配置异地备份时不可靠",
                               confidence=0.9,
                               validity_context='{"environment":["已配S3"]}')
        self.store.semantic.upsert(updated)  # 最新观测携带的新条件覆盖
        self.assertEqual(self.store.semantic.get(fid).validity_context,
                         '{"environment":["已配S3"]}')

    def test_legacy_db_auto_adds_column(self):
        # 旧库无 validity_context 列：打开自动补列，存量行 ''（= 无条件永久有效，
        # 语义与升级前完全一致），升级后新写入正常携带；重开不重复加列（幂等）
        db = self.tmp + "/legacy.db"
        conn = sqlite3.connect(db)
        conn.executescript(_LEGACY_SEMANTIC_DDL)
        conn.execute("INSERT INTO semantic (entity, relation, value, confidence, valid_from) "
                     "VALUES ('雨云', '可靠性', '不稳定', 0.8, '2026-01-01T00:00:00+00:00')")
        conn.commit()
        conn.close()
        store = SqliteStore(db)  # 打开即触发 _ensure_columns 补列
        try:
            cols = [r["name"] for r in store.conn.execute("PRAGMA table_info(semantic)")]
            self.assertIn("validity_context", cols)
            legacy = store.semantic.get(1)
            self.assertEqual(legacy.validity_context, "", "存量行无条件限定，缺省空串")
            fact = SemanticFact(entity="华云", relation="客服", value="响应慢",
                                confidence=0.9, validity_context=VC_JSON)
            fid, _ = store.semantic.upsert(fact)
            row = store.conn.execute("SELECT validity_context FROM semantic WHERE id=?",
                                     (fid,)).fetchone()
            self.assertEqual(row["validity_context"], VC_JSON, "升级后新写入带条件上下文")
        finally:
            store.close()
        reopened = SqliteStore(db)
        try:
            n = sum(1 for r in reopened.conn.execute("PRAGMA table_info(semantic)")
                    if r["name"] == "validity_context")
            self.assertEqual(n, 1, "重开不重复加列（幂等）")
        finally:
            reopened.close()


class TestValidityContextExtraction(unittest.TestCase):
    """写入侧：只有 LLM 主抽取通道产出（过白名单）；显式声明/离线规则/绿色类型恒空。"""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(self.tmp + "/t.db")

    def tearDown(self):
        self.store.close()

    def test_llm_extraction_with_vc_stored_normalized(self):
        # LLM 返回含 validity_context 的 JSON：过 normalize 白名单后入库（未知键丢弃）；
        # 不带该字段的项 -> ""。提示词必须说明可选字段（回归锚）。
        self.assertIn("validity_context", FACT_EXTRACT_PROMPT,
                      "FACT 提取提示词须带可选字段说明（宁缺勿造条款）")
        raw = ('[{"entity": "雨云", "relation": "可靠性", "value": "未配置异地备份时不可靠", '
               '"confidence": 0.8, "validity_context": {"preconditions": ["未配置异地备份"], '
               '"mood": "焦虑", "expires_if": "配置S3备份后"}}, '
               '{"entity": "user", "relation": "prefers", "value": "要点式回答", "confidence": 0.9}]')
        with mock.patch.object(llm, "llm_available", return_value=True), \
             mock.patch.object(llm, "chat", return_value=raw):
            facts = extract_semantic_facts(Event(type="observation",
                                                 content="雨云备份又失败了", source="user"))
        self.assertEqual(len(facts), 2)
        self.assertEqual(facts[0].validity_context, VC_JSON, "未知键 mood 须被丢弃")
        self.assertEqual(facts[1].validity_context, "", "LLM 没给的绝不虚构")
        # 入库（写入唯一入口）后表里是规范化 JSON
        r = store_fact_with_conflict_check(self.store, facts[0])
        row = self.store.conn.execute("SELECT validity_context FROM semantic WHERE id=?",
                                      (r["fact_id"],)).fetchone()
        self.assertEqual(row["validity_context"], VC_JSON)

    def test_explicit_offline_and_green_never_generate(self):
        # 红线：显式声明（EXPLICIT_TYPES）、离线关键词兜底、E8 绿色类型（不走 LLM）
        # 一律空串——用户原话没有的上下文不虚构。绿色类型即使 LLM 可用也不得碰 chat。
        cases = [
            ("绿色经验", Event(type="experience", content="部署 exporter 前先配 systemd",
                               task_context="监控运维")),
            ("绿色环境", Event(type="env_statement", content="ffmpeg 6.0 转码有花屏 bug")),
            ("离线关键词", Event(type="observation", content="我喜欢分点列举")),
            ("显式声明", Event(type="preference_statement", content="请记住：回答要正式")),
        ]
        for label, event in cases:
            with self.subTest(case=label):
                for f in extract_semantic_facts(event):
                    self.assertEqual(f.validity_context, "",
                                     f"{label} 路径不得生成条件上下文")
        with mock.patch.object(llm, "llm_available", return_value=True), \
             mock.patch.object(llm, "chat") as chat_mock:
            facts = extract_semantic_facts(cases[0][1])
        self.assertTrue(facts)
        chat_mock.assert_not_called()
        for f in facts:
            self.assertEqual(f.validity_context, "", "绿色类型恒空串")


class TestValidityContextDisplay(unittest.TestCase):
    """读侧展示：build_context 带 vc 追加条件串（rule 同样追加），无 vc 逐字符不变。"""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(self.tmp + "/t.db")

    def tearDown(self):
        self.store.close()

    def _seed_fact(self, entity: str, relation: str, value: str, vc: str = "",
                   status: str = "active", source_event_ids=None) -> int:
        fact = SemanticFact(entity=entity, relation=relation, value=value,
                            confidence=0.9, status=status,
                            embedding=hash_embed(value, settings.EMBED_FALLBACK_DIM),
                            validity_context=vc,
                            source_event_ids=source_event_ids or [])
        resolve_fact(fact, self.store.aliases.as_map())
        fid, _ = self.store.semantic.upsert(fact)
        return fid

    def test_rows_without_vc_render_char_identical(self):
        # 专项对照断言：无 vc 的事实渲染输出逐字符不变（旧行为格式手拼对照）
        fid = self._seed_fact("user", "prefers", "要点式回答")
        hits = retrieve(self.store, "要点式回答", boost_access=False)
        h = next(h for h in hits if h.kind == "semantic" and h.id == fid)
        inject_provenance(h, self.store)
        self.assertNotIn("vc", h.meta, "无 vc 的事实不得注入 meta.vc")
        expected = f"- (semantic:{h.score:.2f}) {h.text}"
        suffix = provenance_suffix(h)
        if suffix:
            expected += f" {suffix}"
        ctx = build_context([h], store=self.store)  # 注入幂等，渲染必须与旧行逐字符一致
        self.assertEqual(ctx, expected)

    def test_rows_with_vc_append_condition(self):
        # 带 vc 的行在 provenance 后缀后追加 ｜{vc}；rule 行同样追加（规律也可带条件）；
        # 超长条件串钳 ~60 字符加省略号（防吃掉注入预算）
        fid = self._seed_fact("雨云", "可靠性", "未配置异地备份时不可靠", vc=VC_JSON)
        hits = retrieve(self.store, "未配置异地备份时不可靠", boost_access=False)
        h = next(h for h in hits if h.kind == "semantic" and h.id == fid)
        inject_provenance(h, self.store)  # meta.vc 由读侧 provenance 注入（同 evidence 口径）
        self.assertEqual(h.meta.get("vc"), format_validity_context(VC_JSON))
        ctx = build_context([h], store=self.store)
        self.assertIn("｜生效条件: 未配置异地备份；失效: 配置S3备份后", ctx)
        # rule 命中（pending 试用期照样可检索）：[规律] 行尾同样追加条件
        rule_id = self._seed_fact("云服务", "rule", "选厂商先验证备份与客服", vc=VC_JSON,
                                  status="pending", source_event_ids=[101, 102])
        hits = retrieve(self.store, "选厂商先验证备份与客服", boost_access=False)
        h_rule = next(h for h in hits if h.kind == "semantic" and h.id == rule_id)
        ctx_rule = build_context([h_rule], store=self.store)
        self.assertIn("[规律]", ctx_rule)
        self.assertIn("｜生效条件: 未配置异地备份", ctx_rule)
        # 钳长：preconditions 塞长串 -> 条件串截断加省略号，且不超 _VC_MAX_CHARS
        long_vc = '{"preconditions":["' + "很" * 100 + '"]}'
        lid = self._seed_fact("长串", "可靠性", "长条件事实", vc=long_vc)
        hits = retrieve(self.store, "长条件事实", boost_access=False)
        h_long = next(h for h in hits if h.kind == "semantic" and h.id == lid)
        ctx_long = build_context([h_long], store=self.store)
        self.assertIn("…", ctx_long)
        tail = ctx_long.split("｜", 1)[1]
        self.assertLessEqual(len(tail), 60, "条件串须钳在 _VC_MAX_CHARS 内")

    def test_cli_history_and_inspect_display(self):
        # CLI：cmd_history / cmd_inspect 的 semantic 行带条件串；无 vc 行输出不变
        vid = self._seed_fact("雨云", "可靠性", "未配置异地备份时不可靠", vc=VC_JSON)
        pid = self._seed_fact("user", "prefers", "要点式回答")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cmd_history(self.store, _build_parser().parse_args(["history", "雨云"]))
        out = buf.getvalue()
        self.assertIn("条件:生效条件: 未配置异地备份；失效: 配置S3备份后", out)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cmd_history(self.store, _build_parser().parse_args(["history", "user"]))
        self.assertNotIn("条件:", buf.getvalue(), "无 vc 行输出不变")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cmd_inspect(self.store, _build_parser().parse_args(["inspect"]))
        out = buf.getvalue()
        self.assertIn("条件:生效条件: 未配置异地备份", out)
        plain_line = next(ln for ln in out.splitlines() if f"#{pid}" in ln)
        self.assertEqual(plain_line, f"  #{pid} [user] prefers = 要点式回答 (conf=0.9)",
                         "无 vc 行逐字符不变")
        self.assertIn(f"#{vid}", out)


if __name__ == "__main__":
    unittest.main()
