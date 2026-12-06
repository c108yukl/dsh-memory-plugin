"""机制间隐式契约守护测试（V1.7 P0-2）——立碑，不是加功能。

ARCHITECTURE.md §7 的 AST 扫描只管**分层依赖**（谁 import 谁）。本文件守护
ARCHITECTURE.md §9 记的四条**机制与机制之间**的约定——它们不体现在 import 上，
靠注释和调用顺序维系，AST 一条都抓不到：

  C1  arousal 必须三处同步传参           -> TestC1ArousalThreeCallSites
  C2  evidence_count 只由真实观测累积     -> TestC2EvidenceOnlyFromRealObservation
  C3  联想通道零写回                     -> TestC3AssociationChannelIsReadOnly
  C4  绿色通道事实键必须确定性构造         -> TestC4GreenChannelDeterministicKeys

每条契约的守护方式 = 「静态断言（锁调用现场）+ 行为断言（锁可观测后果）」，
行为断言都配了正向对照（把机制反过来跑一遍，证明指标是灵敏的、断言不是恒真的）。

全部离线确定性（tests/__init__ 包级已 mock LLM 三通道；本文件再自包裹兜底）。
"""
from __future__ import annotations

import ast
import os
import pathlib
import tempfile
import unittest
from unittest import mock

from memagent import settings
from memagent.adapters import llm
from memagent.consolidation.conflict_resolver import store_fact_with_conflict_check
from memagent.core import Event, SemanticFact, clock
from memagent.core.clock import iso_to_ts
from memagent.core.vectors import hash_embed
from memagent.encoding import encode_episodic, extract_semantic_facts
from tests._stubs import offline_mode
from memagent.forgetting.decay import recompute_strength
from memagent.learning.strength import compute_strength
from memagent.pipeline import ingest_event
from memagent.retrieval import retrieve
from memagent.retrieval.activation import build_entity_graph
from memagent.storage import SqliteStore

# 后端根（tests/unit/test_contracts.py -> 仓库根/backend）
_ROOT = pathlib.Path(settings.BASE_DIR)


def _compute_strength_calls(rel_path: str) -> list[ast.Call]:
    """取某源码文件里全部 compute_strength(...) 调用节点（含行号，报错可定位）。"""
    src = (_ROOT / rel_path).read_text(encoding="utf-8")
    return [n for n in ast.walk(ast.parse(src))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            and n.func.id == "compute_strength"]


class _ContractBase(unittest.TestCase):
    """四条契约共用的临时库脚手架：每次用例一个独立 sqlite，不碰 data/memory.db。"""

    def setUp(self):
        self._offline = offline_mode()  # 自包裹离线：单文件直跑也不上网
        self._offline.__enter__()
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "t.db"))

    def tearDown(self):
        clock.clear_offset()
        self.store.close()
        self._offline.__exit__(None, None, None)

    # ---------- 种入辅助 ----------
    def _add_fact(self, entity: str, relation: str, value: str, confidence: float = 0.9,
                  status: str = "active") -> int:
        fact = SemanticFact(entity=entity, relation=relation, value=value,
                            confidence=confidence, status=status,
                            embedding=hash_embed(value, settings.EMBED_FALLBACK_DIM))
        fid, _ = self.store.semantic.upsert(fact)
        return fid

    def _audit_count(self, action: str) -> int:
        return self.store.conn.execute(
            "SELECT COUNT(*) FROM meta WHERE action=?", (action,)).fetchone()[0]

    def _snapshot(self, fact_id: int) -> tuple:
        """一条语义事实的全部「不该被动」的字段：置信度 / 证据 / 转正计数。"""
        f = self.store.semantic.get(fact_id)
        return (f.confidence, f.evidence_count, f.hit_count)


class TestC1ArousalThreeCallSites(_ContractBase):
    """守护 §9-C1：arousal 必须在编码 / 再巩固 / 遗忘重算三处同步传参。

    缺一处就出现「写入时高、重算后掉」——同一条记忆写入瞬间带情感分项更抗遗忘，
    一旦被检索或被遗忘重算就掉回无情感基线，只在老化后才暴露。
    """

    # arousal 同步传参的三个调用现场（ARCHITECTURE §9-C1 的表就是这张）
    _SITES = ("memagent/encoding/episodic_encoder.py",   # 编码
              "memagent/retrieval/retriever.py",         # 再巩固（episodic + working 穿透）
              "memagent/forgetting/decay.py")            # 遗忘重算

    def test_encode_retrieve_and_forget_all_pass_arousal(self):
        """静态：三处文件的每个 compute_strength(...) 调用都必须带 arousal=。"""
        for rel in self._SITES:
            calls = _compute_strength_calls(rel)
            self.assertTrue(calls, f"{rel} 应有 compute_strength 调用点"
                                   f"（文件被移动/改名请同步 §9-C1 的调用点表）")
            for call in calls:
                self.assertIn("arousal", {kw.arg for kw in call.keywords},
                              f"{rel}:{call.lineno} 调用 compute_strength 未传 arousal——"
                              "C1 契约要求编码/再巩固/遗忘重算三处同参")

    # ---------- 行为断言 ----------
    @staticmethod
    def _event(content: str, arousal: float) -> Event:
        return Event(content=content, source="user", type="observation",
                     importance=0.7, arousal=arousal)

    def _reference(self, mem, arousal: float | None = None) -> float:
        """手算的含 arousal 参照值：与被测路径同参，少传一处就会对不上。"""
        return compute_strength(
            mem.importance, mem.importance, mem.access_count,
            iso_to_ts(mem.last_access_at or mem.created_at),
            arousal=mem.arousal if arousal is None else arousal,
            category=getattr(mem, "category", "")).score

    def test_arousal_survives_encoding_and_forgetting_recompute(self):
        """编码写入时与 60 天重算后，强度都必须等于含 arousal 的参照值。

        对照：与 arousal=0 的参照值比必须严格更高——证明 arousal 真的进了模型，
        不是「恰好两边都传了空值所以对上了」这种虚假一致。
        """
        hi = encode_episodic(self._event("今天差点出车祸，太吓人了", 0.9))
        lo = encode_episodic(self._event("今天坐地铁回家", 0.0))
        self.assertGreater(hi.strength, lo.strength, "编码阶段：高唤醒写入即更强")
        self.assertAlmostEqual(
            hi.strength,
            compute_strength(0.7, 0.7, 0, clock.now_ts(), arousal=0.9, category="").score,
            places=3, msg="编码阶段强度必须与含 arousal 的参照值一致")

        id_hi = self.store.episodic.add(hi)
        id_lo = self.store.episodic.add(lo)

        clock.set_offset(days=60)  # 时间旅行：arousal 的半衰期延长只有老化后才显形
        for mid in (id_hi, id_lo):
            mem = self.store.episodic.get(mid)
            recomputed = recompute_strength(mem)
            self.assertAlmostEqual(recomputed, self._reference(mem), places=4,
                                   msg="遗忘重算阶段漏传 arousal 会让强度掉回基线")
        s_hi = recompute_strength(self.store.episodic.get(id_hi))
        s_lo = recompute_strength(self.store.episodic.get(id_lo))
        self.assertGreater(s_hi, s_lo, "60 天后高唤醒记忆仍应强于中性对照")

    def test_arousal_survives_retrieval_reconsolidation(self):
        """检索写回（再巩固）重算强度时同样必须带 arousal。"""
        id_hi = self.store.episodic.add(
            encode_episodic(self._event("险些被高空坠物砸中，腿都软了", 0.9)))
        clock.set_offset(days=60)
        retrieve(self.store, "险些被高空坠物砸中", top_k=1)

        mem = self.store.episodic.get(id_hi)
        self.assertEqual(mem.access_count, 1,
                         "前置：该记忆必须被检索命中，本测试才有意义")
        self.assertAlmostEqual(mem.strength, self._reference(mem), places=4,
                               msg="再巩固阶段漏传 arousal 会让强度重算后掉档")
        self.assertGreater(mem.strength, self._reference(mem, arousal=0.0),
                           "再巩固后高唤醒记忆必须严格强于无唤醒基线")


class TestC2EvidenceOnlyFromRealObservation(_ContractBase):
    """守护 §9-C2：evidence_count 只由真实观测累积，检索侧绝不能走 upsert 的 renew 分支。

    renew 会 evidence+1，而 evidence 是联想激活 base 的输入，形成
    「检索放大证据 → 证据抬高激活 → 更易被检索」的自增强回路。
    """
    QUERY = "公司在浦东软件园几号楼"

    @staticmethod
    def _no_association_channel():
        """压高 ACTIVATION_MIN 关掉联想外送：量纯检索写回，隔离 E4 通道。"""
        return mock.patch.object(settings, "ACTIVATION_MIN", 2.0)

    def _seed(self) -> int:
        a = self._add_fact("user", "works_at", "公司在浦东软件园三号楼")
        self._add_fact("cat", "care", "疫苗每年一针")   # 异实体对照：base 不应被带偏
        return a

    def _hit(self, times: int = 5) -> None:
        for _ in range(times):
            with self._no_association_channel():
                retrieve(self.store, self.QUERY, top_k=1)

    def test_retrieval_hit_leaves_evidence_untouched(self):
        fid = self._seed()
        before = self.store.semantic.get(fid).confidence
        self._hit()
        fact = self.store.semantic.get(fid)
        self.assertEqual(fact.evidence_count, 1,
                         "检索不是新证据——evidence 只由真实观测累积")
        self.assertGreater(fact.confidence, before, "置信度再巩固路径照常生效")

    def test_retrieval_hit_writes_no_renew_audit(self):
        """renew 审计是 upsert 续证分支的独有探针：检索路径出现一条即为破线。"""
        self._seed()
        self._hit()
        self.assertEqual(self._audit_count("renew"), 0,
                         "检索写回不得走 upsert 的 renew 分支（C2 契约）")

    def test_activation_base_unmoved_by_retrieval(self):
        """自增强回路的真正入口：evidence 抬高联想激活 base，检索必须碰不动它。"""
        self._seed()
        base_before = build_entity_graph(self.store).base["user"]
        self._hit()
        self.assertEqual(build_entity_graph(self.store).base["user"], base_before,
                         "检索不得抬高联想激活 base（否则检索→证据→激活自我放大）")

    def test_real_observation_still_accrues_evidence(self):
        """正向对照：写入侧真实观测续证时，evidence 与 base 都必须涨。

        证明上面三条不是恒真断言——同一把尺子在这里必须量出变化。
        """
        fid = self._seed()
        base_before = build_entity_graph(self.store).base["user"]
        renew = SemanticFact(
            entity="user", relation="works_at", value="公司在浦东软件园三号楼",
            confidence=0.9,
            embedding=hash_embed("公司在浦东软件园三号楼", settings.EMBED_FALLBACK_DIM))
        store_fact_with_conflict_check(self.store, renew, source="model")

        self.assertEqual(self.store.semantic.get(fid).evidence_count, 2,
                         "写入观测续证才 +1（本测试是上面三条的灵敏度对照）")
        self.assertEqual(self._audit_count("renew"), 1)
        self.assertGreater(build_entity_graph(self.store).base["user"], base_before,
                           "真实证据本就该抬高联想激活 base")


class TestC3AssociationChannelIsReadOnly(_ContractBase):
    """守护 §9-C3：meta.associated 的联想命中不 _reinforce、不 enroll SM-2、不动置信度、不计数。

    把 top + associated 一起喂给 _reinforce 是最自然的写法，也最危险：离得近就能
    转正，转正判定被实体图拓扑左右；RIF 的对照组也会与零写回承诺自相矛盾。
    """
    QUERY = "家里养的猫健康上要注意什么"

    def test_associated_hit_writes_nothing_back(self):
        """联想带出的 active 事实：置信度 / 证据 / 转正计数三者前后全等。"""
        self._add_fact("user", "owns_pet", "家里养了一只猫")     # 直接命中种子
        allergy = self._add_fact("user", "has_allergy", "猫毛过敏")  # 被联想带出
        before = self._snapshot(allergy)

        hits = retrieve(self.store, self.QUERY)
        self.assertIn(allergy, [h.id for h in hits if h.meta.get("associated")],
                      "前置：该事实应经联想通道带出，本测试才有意义")

        self.assertEqual(self._snapshot(allergy), before,
                         "联想通道零写回：不 reinforce、不计数、不续证")

    def test_associated_pending_hit_does_not_count_toward_promotion(self):
        """核心（非恒真）：pending 事实被联想带出时不得累计转正计数。

        为什么必须用 pending：active 事实本来就不进转正计数，用 active 断言
        hit_count 不变是恒真的。pending 事实走「认领噪声级候选」进联想通道后，
        若被 _reinforce 碰到就会 hit_count+1——「离得近」就能转正。
        """
        self._add_fact("user", "owns_pet", "家里养了一只猫")            # 直接命中种子
        pid = self._add_fact("user", "side_note", "会议室投影仪的灯泡该换了",
                             confidence=0.6, status="pending")          # 与查询零字面重合
        before = self._snapshot(pid)

        hits = retrieve(self.store, self.QUERY)
        self.assertIn(pid, [h.id for h in hits if h.meta.get("associated")],
                      "前置：该 pending 事实应被认领进联想通道，本测试才有意义")

        self.assertEqual(self._snapshot(pid), before,
                         "联想带出的事实不得计数（转正只能由直接命中累积）")

    def test_direct_hit_on_pending_does_count_toward_promotion(self):
        """正向对照：同一条 pending 事实走直接命中时必须计数。

        证明上一条的 hit_count 断言是灵敏的——不是「这条路径压根不计数」。
        """
        self._add_fact("user", "owns_pet", "家里养了一只猫")
        pid = self._add_fact("user", "pet_note", "家里养的猫要定期驱虫",
                             confidence=0.6, status="pending")   # 值里含查询关键词 -> 直接命中
        before = self._snapshot(pid)

        retrieve(self.store, self.QUERY, top_k=5)
        after = self._snapshot(pid)
        self.assertGreater(after[0], before[0],
                           "直接命中照常再巩固（+0.02 置信度）——与上一条「联想命中不动置信度」形成对照")
        self.assertEqual(after[1], before[1], "直接命中同样不续证（C2 契约）")
        self.assertEqual(after[2], before[2] + 1,
                         "直接命中必须累计转正计数（本测试是上一条的灵敏度对照）")


class TestC4GreenChannelDeterministicKeys(_ContractBase):
    """守护 §9-C4：绿色通道（GREEN_TYPES）的事实键由规则确定性构造，不能让 LLM 自由命名实体。

    键是 find_conflicts(entity, relation) 的匹配口径。让 LLM 命名 → 同一个 ffmpeg
    被写成多种名字 → 冲突检测落空 → 「最新即正确」的取代退化成平行堆积。
    """

    def test_env_statement_key_deterministic_across_wordings(self):
        """同一工具的不同措辞必须收敛到同一个 (工具名, env_state) 键。"""
        wordings = ["ffmpeg 已经装好了，路径在 /usr/bin/ffmpeg",
                    "ffmpeg 装好了（6.0 版本）",
                    "ffmpeg 现在可用了"]
        keys = set()
        for content in wordings:
            facts = extract_semantic_facts(Event(content=content, type="env_statement"))
            self.assertEqual(len(facts), 1, "绿色类型产出且仅产出一条事实")
            keys.add((facts[0].entity, facts[0].relation))
        self.assertEqual(keys, {("ffmpeg", "env_state")},
                         "不同措辞必须构造出同一个键，否则取代退化成平行堆积")

    def test_experience_key_uses_task_domain_not_wording(self):
        """经验类键取任务域（task_context），与内容措辞无关。"""
        for content in ["先跑 ffprobe 探流再决定参数", "转码前把字幕流单独抽出来"]:
            facts = extract_semantic_facts(
                Event(content=content, type="experience", task_context="视频转码"))
            self.assertEqual((facts[0].entity, facts[0].relation), ("视频转码", "lesson"))

    def test_green_key_ignores_llm_output(self):
        """把 LLM 通道打开并喂一个乱起的名字，产出键仍须是规则构造的。

        证明绿色分支先于 LLM 分支返回——把它挪到 LLM 之后，本测试立刻变红。
        """
        with mock.patch.object(llm, "llm_available", return_value=True), \
                mock.patch.object(llm, "chat", return_value=(
                    '[{"entity":"模型乱起的名字","relation":"whatever","value":"zzz"}]')):
            facts = extract_semantic_facts(
                Event(content="ffmpeg 已经装好了", type="env_statement"))
        self.assertEqual((facts[0].entity, facts[0].relation), ("ffmpeg", "env_state"),
                         "绿色通道不得让 LLM 自由命名实体")

    def test_green_replacement_not_parallel_accumulation(self):
        """端到端真实故障：同一工具的两条不同措辞声明必须取代，不得平行堆积。"""
        first = "ffmpeg 已经装好了，路径在 /usr/bin/ffmpeg"
        second = "ffmpeg 装好了（6.0 版本，支持 AV1）"
        ingest_event(self.store, first, type="env_statement", use_llm=False)
        ingest_event(self.store, second, type="env_statement", use_llm=False)

        # 注：落库的值经实体归一做了全角→半角折叠，故按归一后形式比较
        active = [f for f in self.store.semantic.fetch(status="active")
                  if f.entity == "ffmpeg"]
        self.assertEqual(len(active), 1, "键不确定会在这里表现为多条 active 平行堆积")
        self.assertIn("av1", active[0].value.lower(), "最新即正确：留新值")

        history = self.store.semantic.fetch_history("ffmpeg", "env_state")
        self.assertEqual(len(history), 2, "版本链保留可回溯")
        superseded = [h for h in history if h.status == "superseded"]
        self.assertEqual(len(superseded), 1)
        self.assertIn("usr/bin", superseded[0].value, "旧版版本号被取代但保留可回溯")


if __name__ == "__main__":
    unittest.main()
