"""P2-4 受控命令沙箱测试（Grounded Loop）：白名单 + 拒绝矩阵 + 结构化结果入库。

经验由真实退出码淬炼（外部断裂 6）：run_command 执行白名单内只读检查命令，
退出码与输出经 remember() 走 E8 通道沉淀为结构化经验——本文件锁定安全边界
（决策点 D5-a 最严档）与入库克制（失败必入库、成功防抖）。

覆盖点（对应任务规格测试清单，净增 12 个用例的预算内合并）：
  1. 白名单放行：mock 执行 + argvec 直传断言 + 审计 + 成功经验入库；
  2. 拒绝矩阵：白名单外/元字符/引号包裹的注入/换行/空命令/解析失败——一律
     不执行、必有 sandbox_denied 审计、回填文本含原因；
  3. 防抖：同任务域同 outcome 近重复成功跳过入库（sandbox_dedup_skip），
     失败必入库（教训优先）、outcome 翻转不防抖、跨任务域互不干扰；
  4. outcome 映射：退出码 → success/failure（非文本正则），episodic.outcome
     与技能统计 update_stats 同步（P0-2 守卫：任务域恒非空，技能必产）；
  5. 超时/文件不存在/OSError → 结构化错误回填，不炸循环；
  6. 输出截断 2000（入库摘要另有 120 字封顶——入库克制）；
  7. context 缺省取命令首 token（小写归一）、显式 context 覆盖；
  8. 工具注册与参数防呆：未知参数拒绝、deep 等既有工具零回归、提示词同步；
  9. 纯函数层：白名单匹配（空表/大小写归一/1 元组语义）与元字符扫描；
  10. 真进程冒烟（唯一的真进程）：临时目录下 python --version 验证 argvec
      直传路径（subprocess.run(list, shell=False)）端到端可用。

除冒烟测试外 subprocess 一律 mock，全离线确定性（tests/__init__ 包级已
mock LLM 四通道；本文件再自包裹兜底）。
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from unittest import mock

from memagent import settings
from memagent.agent import (
    TOOL_REGISTRY,
    ToolCall,
    ToolContext,
    build_tools_prompt,
    execute_tool,
)
from memagent.agent.toolkit import _allowlisted, _find_metachar_token
from memagent.core import clock
from tests._stubs import offline_mode
from memagent.storage import SqliteStore


def _fake_run(returncode: int = 0, stdout: str = "", stderr: str = ""):
    """造一个假的 subprocess.run：返回 CompletedProcess（离线确定性）。"""

    def run(tokens, **kw):
        return subprocess.CompletedProcess(args=tokens, returncode=returncode,
                                           stdout=stdout, stderr=stderr)
    return run


class SandboxTestCase(unittest.TestCase):
    def setUp(self):
        self._offline = offline_mode()  # 自包裹离线：单文件直跑也不上网
        self._offline.__enter__()
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "t.db"))
        self.ctx = ToolContext(store=self.store)

    def tearDown(self):
        clock.clear_offset()
        self.store.close()
        self._offline.__exit__(None, None, None)

    def _run(self, command: str, **extra):
        args = {"command": command}
        args.update(extra)
        return execute_tool(self.store, ToolCall("run_command", args), self.ctx)

    def _audit(self, action: str) -> int:
        return self.store.conn.execute(
            "SELECT COUNT(*) FROM meta WHERE action=?", (action,)).fetchone()[0]

    def _episodic(self):
        return self.store.episodic.fetch(status="active", limit=10 ** 9)

    def _lessons(self, entity: str | None = None):
        facts = self.store.semantic.fetch(status="active", limit=10 ** 9)
        facts = [f for f in facts if f.relation == "lesson"]
        if entity is not None:
            facts = [f for f in facts if f.entity == entity]
        return facts


class TestAllowAndDeny(SandboxTestCase):
    """1. 白名单放行 + 2. 拒绝矩阵：放行的全链路留痕，拒绝的零执行必审计。"""

    def test_allowlist_run_executes_audits_and_ingests(self):
        with mock.patch("memagent.agent.toolkit.subprocess.run",
                        side_effect=_fake_run(0, stdout="M app.txt")) as mrun:
            res = self._run("git status -s")
        self.assertTrue(res.ok)
        self.assertIn("命令 git status -s", res.text)
        self.assertIn("退出码 0（成功）", res.text)
        self.assertIn("M app.txt", res.text)
        # argvec 直传：位置参数列表 + shell=False + 超时 + cwd 锁定
        mrun.assert_called_once()
        kw = mrun.call_args.kwargs
        self.assertEqual(mrun.call_args.args[0], ["git", "status", "-s"])
        self.assertFalse(kw["shell"])
        self.assertEqual(kw["timeout"], settings.SANDBOX_TIMEOUT)
        self.assertEqual(kw["cwd"], settings.SANDBOX_CWD)
        # 审计：执行记 sandbox_exec，无拒绝无防抖
        self.assertEqual(self._audit("sandbox_exec"), 1)
        self.assertEqual(self._audit("sandbox_denied"), 0)
        self.assertEqual(self._audit("sandbox_dedup_skip"), 0)
        # 入库：情景（category=experience, outcome=success, source=tool）
        # + 语义事实 (任务域, lesson) + 技能（任务域恒非空 → P0-2 守卫放行）
        epis = self._episodic()
        self.assertEqual(len(epis), 1)
        self.assertEqual((epis[0].category, epis[0].outcome, epis[0].source),
                         ("experience", "success", "tool"))
        lessons = self._lessons("git")
        self.assertEqual(len(lessons), 1)
        self.assertIn("命令 git status -s", lessons[0].value)
        skills = self.store.procedural.fetch()
        self.assertEqual([s.name for s in skills], ["git"])
        self.assertEqual(skills[0].success_count, 1)

    def test_deny_matrix_never_executes_always_audits(self):
        cases = [
            # (命令, 期望回填关键词)——覆盖任务规格的拒绝矩阵全项
            ("git push", "白名单"),                      # 次 token 不在表
            ("rm -rf x", "白名单"),                      # 首 token 不在表
            ("git status; rm -rf /", "元字符"),          # 元字符；先于白名单拦截
            ("python -c \"import os\"", "白名单"),       # -c = 任意代码，不在表
            ("python", "白名单"),                        # 裸解释器（次 token 缺省不匹配）
            ("echo `whoami`", "元字符"),                 # 反引号
            ("a | b", "元字符"),                         # 管道
            ("git diff > /tmp/x", "元字符"),             # 重定向
            ("git diff < /etc/passwd", "元字符"),        # 输入重定向
            ("git log $HOME", "元字符"),                 # 变量展开
            ('git commit -m "a; b"', "元字符"),          # 引号包裹的注入：剥引号后照样拦
            ("git status\nrm -rf /", "换行"),            # 多行命令：raw 层拦截
            ("", "空命令"),                              # 空命令
            ("   ", "空命令"),                           # 纯空白
            ('git log "未闭合', "解析失败"),              # shlex 解析失败
        ]
        with mock.patch("memagent.agent.toolkit.subprocess.run") as mrun:
            for command, keyword in cases:
                with self.subTest(command=command):
                    res = self._run(command)
                    self.assertFalse(res.ok, "拒绝必须以失败回填，不给含糊成功")
                    self.assertIn("已拒绝", res.text)
                    self.assertIn(keyword, res.text)
        mrun.assert_not_called()  # 全矩阵零执行
        self.assertEqual(self._audit("sandbox_denied"), len(cases))
        self.assertEqual(self._audit("sandbox_exec"), 0)
        self.assertEqual(self._episodic(), [])            # 拒绝路径零入库
        self.assertEqual(self.store.procedural.fetch(), [])  # 连技能也不建


class TestDedupDebounce(SandboxTestCase):
    """3. 防抖（红线 4）：成功防刷版本链（执行照常），失败必入库。"""

    def test_success_debounce_skips_ingest_but_still_executes(self):
        # (a) 同任务域同输出连跑两次：第二次跳过入库，但执行与回填照常
        stdout = "On branch main\nnothing to commit"
        with mock.patch("memagent.agent.toolkit.subprocess.run",
                        side_effect=_fake_run(0, stdout=stdout)):
            first = self._run("git status")
            second = self._run("git status")
        self.assertTrue(first.ok and second.ok)
        self.assertEqual(self._audit("sandbox_exec"), 2, "执行照常：防抖只挡沉淀")
        self.assertEqual(len(self._episodic()), 1, "近重复成功不刷情景链")
        self.assertEqual(len(self._lessons("git")), 1, "不刷语义版本链")
        self.assertEqual(self._audit("sandbox_dedup_skip"), 1)
        self.assertIn("近重复", second.text, "跳过原因照常回填模型")
        self.assertIn("On branch main", second.text, "执行结果照常回填模型")
        # (b) 防抖按任务域收窄：git 域的经验拦不住 docker 域的入库
        with mock.patch("memagent.agent.toolkit.subprocess.run",
                        side_effect=_fake_run(0, stdout="same output")):
            self._run("docker ps")
        self.assertEqual(self._audit("sandbox_dedup_skip"), 1)
        self.assertEqual(sorted(f.entity for f in self._lessons()),
                         ["docker", "git"])
        # (c) 显式 context 的域独立防抖：同 context 同输出第二次跳过
        with mock.patch("memagent.agent.toolkit.subprocess.run",
                        side_effect=_fake_run(0, stdout="M a.txt")):
            self._run("git status", context="部署任务")
            self._run("git status", context="部署任务")
        self.assertEqual(self._audit("sandbox_dedup_skip"), 2)
        self.assertEqual(len(self._lessons("部署任务")), 1)
        self.assertEqual(len(self._episodic()), 3)  # git 成功 + docker + 部署任务成功

    def test_failure_always_ingests_and_flip_not_debounced(self):
        # (a) 同任务域两次完全相同的失败：每次都入库（教训优先，无防抖）
        stderr = "fatal: not a git repository"
        with mock.patch("memagent.agent.toolkit.subprocess.run",
                        side_effect=_fake_run(1, stderr=stderr)):
            self._run("git status")
            self._run("git status")
        self.assertEqual(self._audit("sandbox_dedup_skip"), 0)
        self.assertEqual(len(self._episodic()), 2, "失败结果每次必入库")
        all_rows = self.store.conn.execute(
            "SELECT * FROM semantic WHERE relation='lesson' AND entity='git'"
        ).fetchall()
        lessons = [self.store.semantic._from_row(r) for r in all_rows]
        self.assertEqual(len(lessons), 1, "同键续证不堆新行")
        # P2-3 L3：连续两次失败 → 任务域信念收回待重证（最新教训转 pending，
        # 检索命中 PROMOTE_MIN_HITS 次可挣回；成功清零连续计数）——
        # 原断言 active==1 按翻转语义有意更新，见 test_p2_belief.py
        self.assertEqual(lessons[0].status, "pending", "双次失败 → 信念收回")
        self.assertEqual(self._audit("belief_flipped"), 1)
        # (b) 先失败后成功：outcome 不同不算近重复，成功照常入库
        with mock.patch("memagent.agent.toolkit.subprocess.run",
                        side_effect=_fake_run(0, stdout=stderr)):
            res = self._run("git status")
        self.assertEqual(self._audit("sandbox_dedup_skip"), 0)
        self.assertIn("经验已入库", res.text)
        self.assertEqual(len(self._episodic()), 3)


class TestOutcomeAndErrors(SandboxTestCase):
    """4. outcome 映射 + 5. 执行期异常：退出码判定、技能统计、结构化错误。"""

    def test_exit_code_maps_to_outcome_and_skill_stats(self):
        # exit 0 → success：技能统计被真实数据源喂上（首次创建即计 1 次）
        with mock.patch("memagent.agent.toolkit.subprocess.run",
                        side_effect=_fake_run(0, stdout="ok")):
            res = self._run("git status")
        self.assertTrue(res.ok)
        self.assertIn("退出码 0（成功）", res.text)
        skill = self.store.procedural.fetch()[0]
        self.assertEqual((skill.success_count, skill.failure_count, skill.usage_count),
                         (1, 0, 1), "exit 0 → success 喂给 update_stats")
        # 非 0 → failure：统计与 episodic.outcome 同步（fetch 按 id 倒序，最新在前）
        with mock.patch("memagent.agent.toolkit.subprocess.run",
                        side_effect=_fake_run(2, stderr="err")):
            res = self._run("git status")
        self.assertTrue(res.ok, "命令失败≠工具失败：拿到退出码就是成功的核查")
        self.assertIn("退出码 2（失败）", res.text)
        skill = self.store.procedural.fetch()[0]
        self.assertEqual((skill.success_count, skill.failure_count, skill.usage_count),
                         (1, 1, 2), "非 0 → failure：技能成功率有了真实数据源")
        self.assertLess(skill.success_rate, 1.0)
        self.assertIn("err", skill.policy, "E8 经验进化：失败教训成为技能新 policy")
        self.assertEqual([e.outcome for e in self._episodic()], ["failure", "success"])

    def test_exec_errors_report_structured_without_crashing(self):
        cases = [
            (subprocess.TimeoutExpired(cmd=["git"], timeout=10), "强杀"),
            (FileNotFoundError(2, "No such file"), "启动失败"),
            (OSError("permission denied"), "启动失败"),
        ]
        executed = 0
        for exc, keyword in cases:
            with self.subTest(exc=type(exc).__name__):
                with mock.patch("memagent.agent.toolkit.subprocess.run",
                                side_effect=exc):
                    res = self._run("git status")
                executed += 1
                self.assertFalse(res.ok)
                self.assertIn(keyword, res.text)
                if isinstance(exc, subprocess.TimeoutExpired):
                    self.assertIn(str(settings.SANDBOX_TIMEOUT), res.text)
        self.assertEqual(self._audit("sandbox_exec"), executed,
                         "已实际启动的命令记执行审计（异常也是执行结果）")
        self.assertEqual(self._episodic(), [], "未取得退出码不沉淀经验")


class TestTruncationAndDomain(SandboxTestCase):
    """6. 输出截断 + 7. 任务域来源。"""

    def test_output_truncation_and_ingest_summary_cap(self):
        # 巨型单行 stdout：回填 SANDBOX_OUTPUT_MAX_CHARS 封顶；入库摘要取首行再 120 字封顶
        huge = settings.SANDBOX_OUTPUT_MAX_CHARS + 1000
        with mock.patch("memagent.agent.toolkit.subprocess.run",
                        side_effect=_fake_run(0, stdout="x" * huge)):
            res = self._run("git status")
        self.assertTrue(res.ok)
        self.assertIn("x" * settings.SANDBOX_OUTPUT_MAX_CHARS, res.text)
        self.assertNotIn("x" * (settings.SANDBOX_OUTPUT_MAX_CHARS + 10), res.text)
        self.assertIn("已截断", res.text)
        self.assertIn(str(huge), res.text)
        summary = self._episodic()[0].summary
        self.assertLessEqual(len(summary), 200)
        self.assertNotIn("x" * 200, summary)
        # stdout/stderr 合并回填
        with mock.patch("memagent.agent.toolkit.subprocess.run",
                        side_effect=_fake_run(1, stdout="part1\n", stderr="part2")):
            res = self._run("git diff")
        self.assertIn("part1", res.text)
        self.assertIn("part2", res.text)
        # 空输出也照常入库（成功事实，标记（无输出））
        with mock.patch("memagent.agent.toolkit.subprocess.run",
                        side_effect=_fake_run(0, stdout="")):
            res = self._run("git log")
        self.assertIn("（无输出）", res.text)
        self.assertEqual(len(self._episodic()), 3)
        self.assertEqual(self._audit("sandbox_dedup_skip"), 0)

    def test_task_domain_default_first_token_and_explicit_override(self):
        # 缺省：命令首 token 小写归一作任务域
        with mock.patch("memagent.agent.toolkit.subprocess.run",
                        side_effect=_fake_run(0, stdout="one")):
            self._run("git status")
        self.assertEqual([f.entity for f in self._lessons("git")], ["git"])
        # 显式 context 覆盖：语义事实与情景记忆的 context 同步任务域
        with mock.patch("memagent.agent.toolkit.subprocess.run",
                        side_effect=_fake_run(0, stdout="two")):
            self._run("git status", context="部署任务")
        self.assertEqual([f.entity for f in self._lessons("部署任务")], ["部署任务"])
        self.assertEqual(self._episodic()[0].context, "部署任务")
        # 空白 context 等价缺省（P0-2 守卫依赖任务域非空：首 token 兜底）。
        # 用失败运行断言（失败必入库、无防抖），情景 context 直接暴露兜底出的域；
        # 成功运行会同域近重复被防抖吸收（hash 嵌入下同前缀文本余弦极高），
        # 计数不可作断言依据
        with mock.patch("memagent.agent.toolkit.subprocess.run",
                        side_effect=_fake_run(1, stderr="boom")):
            self._run("git log", context="  ")
        newest = self._episodic()[0]
        self.assertEqual((newest.context, newest.outcome), ("git", "failure"))


class TestRestatementStillGuards(SandboxTestCase):
    """复述拦截照常跑（无害）：模型把工具回填文本原样抄写时仍被拦。"""

    def test_restatement_of_tool_result_is_rejected(self):
        exp_text = "命令 git status 退出码 0（成功）：M a.txt"
        ctx = ToolContext(store=self.store, injected_texts=(exp_text,))
        with mock.patch("memagent.agent.toolkit.subprocess.run",
                        side_effect=_fake_run(0, stdout="M a.txt")):
            res = execute_tool(self.store,
                               ToolCall("run_command", {"command": "git status"}), ctx)
        self.assertTrue(res.ok, "执行本身照常成功")
        self.assertIn("复述拦截", res.text)
        self.assertEqual(self._audit("remember_rejected"), 1)
        self.assertEqual(self._episodic(), [])


class TestRegistryAndGuard(SandboxTestCase):
    """8. 工具注册与参数防呆：既有机制对新工具生效，既有工具零回归。"""

    def test_registration_args_guard_prompt_and_no_regression(self):
        # 注册表：紧参数键（未知参数拒绝的依据）
        self.assertIn("run_command", TOOL_REGISTRY)
        self.assertEqual(TOOL_REGISTRY["run_command"].args_keys,
                         frozenset({"command", "context"}))
        # 参数防呆（既有机制）对新工具生效：未知参数在分发层拒绝，不进沙箱链
        with mock.patch("memagent.agent.toolkit.subprocess.run") as mrun:
            res = execute_tool(self.store, ToolCall(
                "run_command", {"command": "git status", "cwd": "/etc"}), self.ctx)
        self.assertFalse(res.ok)
        self.assertIn("参数无效", res.text)
        self.assertIn("调用未执行", res.text)
        mrun.assert_not_called()
        self.assertEqual(self._audit("sandbox_denied"), 0)
        # 提示词清单同步：何时该用、白名单约束、context 参数都在
        prompt = build_tools_prompt()
        self.assertIn("run_command", prompt)
        self.assertIn("白名单", prompt)
        self.assertIn("context", prompt)
        # 既有工具零回归：deep 检索（离线降级快搜）与 status 照常
        res = execute_tool(self.store, ToolCall(
            "memory_search", {"query": "随便查", "deep": "true"}), self.ctx)
        self.assertTrue(res.ok)
        self.assertIn("没有检索到", res.text)
        self.assertTrue(execute_tool(self.store, ToolCall("memory_status", {}),
                                     self.ctx).ok)


class TestPureFunctions(unittest.TestCase):
    """9. 纯函数层：白名单匹配与元字符扫描（不碰库不碰进程）。"""

    def test_allowlist_and_metachar_scan(self):
        # (首token, 次token) 对：长度 2 的对匹配前两个 token、其余是自由参数
        self.assertTrue(_allowlisted(["git", "status"]))
        self.assertTrue(_allowlisted(["git", "status", "-s", "--branch"]))
        self.assertTrue(_allowlisted(["git", "log", "--oneline", "-5"]))
        self.assertTrue(_allowlisted(["pip", "show", "flask"]))
        # 次 token 不在表 → 拒
        self.assertFalse(_allowlisted(["git", "push", "origin"]))
        self.assertFalse(_allowlisted(["pip", "install", "requests"]))
        self.assertFalse(_allowlisted(["python", "-c", "import os"]))
        self.assertFalse(_allowlisted(["git"]))          # 裸 git 无次 token
        self.assertFalse(_allowlisted(["rm", "-rf", "x"]))
        self.assertFalse(_allowlisted(["nmap", "-sV"]))
        # 长度 1 的对 = 只允许该单词单独成命令；ls/dir 已移除（shell 内置命令，
        # Windows 裸进程必 WinError 2——实测翻车，目录/文件读取走 list_dir/read_file）
        self.assertFalse(_allowlisted(["ls"]))
        self.assertFalse(_allowlisted(["dir"]))
        self.assertTrue(_allowlisted(["ipconfig"]))
        self.assertTrue(_allowlisted(["tasklist"]))
        self.assertTrue(_allowlisted(["where"]))
        self.assertFalse(_allowlisted(["where", "/r", "x", "*.py"]),
                         "长度 1 的对：where 不接受任何参数")
        # 首 token 小写归一：换大小写既不构成「白名单外」的假象，也不放过白名单内
        self.assertTrue(_allowlisted(["GIT", "STATUS"]))
        self.assertTrue(_allowlisted(["Git", "Status", "-s"]))
        self.assertFalse(_allowlisted(["GIT", "PUSH"]))
        self.assertFalse(_allowlisted(["LS", "-la"]))
        self.assertFalse(_allowlisted([]))               # 空 token 防御式拒绝
        # 元字符扫描：; | & ` $ > <（换行由 raw 层拦，见拒绝矩阵）
        self.assertIsNone(_find_metachar_token(["git", "status"]))
        self.assertIsNone(_find_metachar_token(["pip", "show", "a-bc_d9"]))
        # 普通参数无元字符（是否放行是白名单的事，不是元字符扫描的事）
        self.assertIsNone(_find_metachar_token(["git", "clean", "-fd"]))
        for token in ("a;b", "a|b", "a&b", "`x`", "a$b", "a>b", "a<b", ";", "|"):
            self.assertEqual(_find_metachar_token([token]), token)


class TestRealProcessSmoke(SandboxTestCase):
    """10. 真进程冒烟（唯一的真进程，其余全 mock）：验证 argvec 直传路径。"""

    def test_python_version_real_process_end_to_end(self):
        # 真跑白名单命令：跨过 shlex → 元字符 → 白名单 → subprocess.run(list,
        # shell=False) → 退出码 → 经验入库全链路；cwd 锁在临时目录
        with mock.patch.object(settings, "SANDBOX_CWD", self.tmp):
            res = self._run("python --version")
        self.assertTrue(res.ok)
        self.assertIn("命令 python --version", res.text)
        self.assertIn("退出码 0（成功）", res.text)
        self.assertIn("Python", res.text, "真进程 stdout 应含解释器版本行")
        self.assertEqual(self._audit("sandbox_exec"), 1)
        self.assertEqual(self._audit("sandbox_denied"), 0)
        self.assertEqual(len(self._episodic()), 1)
        self.assertEqual(self._episodic()[0].outcome, "success")
        self.assertEqual([f.entity for f in self._lessons("python")], ["python"])
        # 真进程环境下拒绝路径同样不执行（无 mock 兜底也不破防）
        res = self._run("python -c \"import os; os.system('echo pwned')\"")
        self.assertFalse(res.ok)
        self.assertIn("已拒绝", res.text)
        self.assertEqual(self._audit("sandbox_exec"), 1)   # 仍是冒烟那一次
        self.assertEqual(self._audit("sandbox_denied"), 1)
        self.assertEqual(len(self._episodic()), 1)


class TestNativeReadTools(SandboxTestCase):
    """原生只读工具 list_dir/read_file（替代 ls/dir 的跨平台实现）：
    路径 confinement 到工作区、截断、二进制拒绝、零进程启动。
    工作区基准：settings.SANDBOX_CWD 在测试中 patch 到临时目录（生产=项目根）。
    断言口径：execute_tool 把 ToolError 捕获为 ExecResult(ok=False, text=错误)，
    与 run_command 的拒绝路径同款。"""

    def setUp(self):
        super().setUp()
        self._cwd_patch = mock.patch.object(settings, "SANDBOX_CWD", self.tmp)
        self._cwd_patch.start()

    def tearDown(self):
        self._cwd_patch.stop()
        super().tearDown()

    def _tool(self, name, args):
        return execute_tool(self.store, ToolCall(name, args), self.ctx)

    def test_list_dir_default_and_subdir(self):
        res = self._tool("list_dir", {})
        self.assertTrue(res.ok, res.text)
        self.assertIn("目录", res.text)
        os.makedirs(os.path.join(self.tmp, "子目录"), exist_ok=True)
        with open(os.path.join(self.tmp, "子目录", "a.txt"), "w", encoding="utf-8") as f:
            f.write("hello")
        res = self._tool("list_dir", {"path": "子目录"})
        self.assertTrue(res.ok, res.text)
        self.assertIn("a.txt", res.text)
        self.assertIn("[文件]", res.text)

    def test_list_dir_confines_to_workspace(self):
        res = self._tool("list_dir", {"path": os.path.join("..", "..")})
        self.assertFalse(res.ok)
        self.assertIn("越出工作区", res.text)
        res = self._tool("list_dir", {"path": "C:" + os.sep + "Windows"})
        self.assertFalse(res.ok)
        self.assertIn("越出工作区", res.text, "绝对路径出区同样拒绝")

    def test_list_dir_missing_and_truncation(self):
        res = self._tool("list_dir", {"path": "不存在目录"})
        self.assertFalse(res.ok)
        self.assertIn("不存在", res.text)
        for i in range(settings.LIST_DIR_MAX_ENTRIES + 5):
            os.makedirs(os.path.join(self.tmp, f"d{i:03d}"), exist_ok=True)
        res = self._tool("list_dir", {})
        self.assertTrue(res.ok, res.text)
        self.assertIn("已截断", res.text)

    def test_read_file_text_and_truncate(self):
        p = os.path.join(self.tmp, "notes.txt")
        with open(p, "w", encoding="utf-8") as f:
            f.write("第一行" + chr(10) + "长" * settings.READ_FILE_MAX_CHARS)
        res = self._tool("read_file", {"path": "notes.txt"})
        self.assertTrue(res.ok, res.text)
        self.assertIn("第一行", res.text)
        self.assertIn("已截断", res.text, "超上限文件应截断并注明")
        res = self._tool("read_file", {"path": "missing.txt"})
        self.assertFalse(res.ok)
        self.assertIn("不存在", res.text)

    def test_read_file_rejects_binary_and_outside(self):
        p = os.path.join(self.tmp, "bin.dat")
        with open(p, "wb") as f:
            f.write(bytes([0, 1]) + b"binary")
        res = self._tool("read_file", {"path": "bin.dat"})
        self.assertFalse(res.ok)
        self.assertIn("二进制", res.text)
        res = self._tool("read_file", {"path": os.path.join("..", "..", "secret.txt")})
        self.assertFalse(res.ok)
        self.assertIn("越出工作区", res.text)

    def test_run_command_dir_now_denied_by_allowlist(self):
        """实测翻车回归：dir/ls 移出白名单后，裸调得到明确的白名单拒绝
        （而非 WinError 2 的启动失败），目录读取由 list_dir 承担。"""
        with mock.patch("memagent.agent.toolkit.subprocess.run") as mr:
            res = self._tool("run_command", {"command": "dir"})
            mr.assert_not_called()
        self.assertFalse(res.ok)
        self.assertIn("白名单", res.text)


if __name__ == "__main__":
    unittest.main()
