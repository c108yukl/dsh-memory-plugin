# -*- coding: utf-8 -*-
"""配置档（profile）测试：全部离线确定性，既不读用户的 config/ 与根 .env，
也不发任何网络请求、不碰真实数据库。

手法：tempfile 造一棵临时项目树（<tmp>/.env + <tmp>/config/*.env），
patch memagent.profiles.BASE_DIR 指向它（config_dir() 由 BASE_DIR 现算，
所以只需这一个 patch 点）；os.environ 用本文件的 _clean_env() 隔离 MEMAGENT_*，
避免宿主机 export 干扰判定，退出时自动还原。

覆盖：.env 解析细节 / 三层优先级（真实 env > profile > 根 .env）/ 无档时
行为只有根 .env / --profile 两种写法与误判防护 / available_profiles 筛选 /
LocalStudioClient._headers 的 Authorization 有无。
"""
from __future__ import annotations

import contextlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from memagent import profiles, settings
from memagent.adapters.llm.local_client import LocalStudioClient


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@contextlib.contextmanager
def _clean_env(overrides: dict):
    """隔离「环境变量级的配置干扰」，只动 MEMAGENT_* 与 PROFILE_TEST_*。

    为什么不用 `_clean_env(...)`：mock 退出时会把
    **全部**原变量逐个写回，而 Windows 对单个环境变量有 32767 字符上限——IDE 注入的
    `ACC_PRODUCT_CONFIG_V3`（实测近 50 万字符）一写回就抛 ValueError，把用例炸成
    ERROR（报错点在 mock 的还原阶段，与用例内容毫无关系，极难排查）。
    本组用例真正需要的语义只是「没有配置级环境变量干扰」，逐个摘掉前缀即可；
    顺带也不再破坏 PATH 之类无关变量。
    """
    prefix = ("MEMAGENT_", "PROFILE_TEST_")
    saved = {k: v for k, v in os.environ.items() if k.startswith(prefix)}
    for k in saved:
        del os.environ[k]
    os.environ.update({k: str(v) for k, v in (overrides or {}).items()})
    try:
        yield
    finally:
        for k in [k for k in os.environ if k.startswith(prefix)]:
            del os.environ[k]
        os.environ.update(saved)


class ReadEnvFileTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_skips_comments_blanks_and_equals_less_lines(self):
        f = self.root / "a.env"
        _write(f, "\n".join([
            "# 注释行",
            "   ",
            "   # 缩进的注释",
            "没有等号的一行",
            "KEY=value",
            "",
        ]))
        self.assertEqual({"KEY": "value"}, profiles.read_env_file(f))

    def test_key_and_value_are_stripped_and_split_on_first_equals(self):
        f = self.root / "b.env"
        _write(f, "  A  =  1  \nB= x=y=z \nC=\n")
        self.assertEqual({"A": "1", "B": "x=y=z", "C": ""}, profiles.read_env_file(f))

    def test_missing_file_is_empty_dict(self):
        self.assertEqual({}, profiles.read_env_file(self.root / "不存在.env"))


class LoadEnvFilesTest(unittest.TestCase):
    """优先级三连：真实 env > 生效档文件 > 内置默认；**具名档不与根 .env 叠加**。

    「不叠加」是 2026-09-16 重修的核心语义（旧版是覆盖层）：档 = 一份完整独立配置，
    否则同一份档在不同时间切过去行为不同，且保存动作会把档里的值烧进根 .env。
    下面 test_profile_file_is_independent_of_root_env 就是这条语义的哨兵。
    """

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        _write(self.root / ".env", "PROFILE_TEST_A=root\nPROFILE_TEST_B=root_only\n")
        _write(self.root / "config" / "p1.env",
               "PROFILE_TEST_B=profile\nPROFILE_TEST_C=profile_only\n")
        patcher = mock.patch.object(profiles, "BASE_DIR", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_real_env_beats_profile_file(self):
        env = {"MEMAGENT_PROFILE": "p1", "PROFILE_TEST_A": "real", "PROFILE_TEST_C": "real"}
        with _clean_env(env):
            self.assertEqual("p1", profiles.load_env_files())
            self.assertEqual("real", os.environ["PROFILE_TEST_A"])   # 真实 env 赢任何文件
            self.assertEqual("real", os.environ["PROFILE_TEST_C"])   # 真实 env 赢 profile

    def test_profile_file_is_independent_of_root_env(self):
        with _clean_env({"MEMAGENT_PROFILE": "p1"}):
            self.assertEqual("p1", profiles.load_env_files())
            self.assertEqual("profile", os.environ["PROFILE_TEST_B"])     # 档里的值
            self.assertEqual("profile_only", os.environ["PROFILE_TEST_C"])
            # 关键断言：只写在根 .env 的键**不许**渗进具名档
            self.assertNotIn("PROFILE_TEST_A", os.environ,
                             "具名档叠加了根 .env：档就不是独立配置了（旧语义的根因）")

    def test_no_profile_means_root_env_only(self):
        with _clean_env({}):
            self.assertIsNone(profiles.load_env_files())
            self.assertEqual("root", os.environ["PROFILE_TEST_A"])
            self.assertEqual("root_only", os.environ["PROFILE_TEST_B"])
            self.assertNotIn("PROFILE_TEST_C", os.environ)   # 档里的键一个都不许漏进来

    def test_missing_profile_file_falls_back_to_root_env(self):
        """档名拼错时不炸，但退回根 .env（CLI 会在 main() 里当场报错拦下这种输入）。"""
        with _clean_env({"MEMAGENT_PROFILE": "不存在的档"}):
            self.assertEqual("不存在的档", profiles.load_env_files())
            self.assertEqual("root_only", os.environ["PROFILE_TEST_B"])

    def test_root_env_can_pick_default_profile(self):
        _write(self.root / ".env",
               "MEMAGENT_PROFILE=p1\nPROFILE_TEST_A=root\nPROFILE_TEST_B=root_only\n")
        with _clean_env({}):
            self.assertEqual("p1", profiles.load_env_files())
            self.assertEqual("profile", os.environ["PROFILE_TEST_B"])


class ProfileSourceAndCompletenessTest(unittest.TestCase):
    """来源标注与「缺键」清单：配置问题不再靠猜（UI 靠这两个接口画徽章与提示）。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        patcher = mock.patch.object(profiles, "BASE_DIR", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_sources_distinguish_env_profile_root_and_default(self):
        _write(self.root / ".env", "PROFILE_TEST_A=root\n")
        _write(self.root / "config" / "p1.env", "PROFILE_TEST_A=profile\nPROFILE_TEST_B=only\n")
        with _clean_env({"MEMAGENT_PROFILE": "p1", "PROFILE_TEST_A": "real"}):
            profiles.load_env_files()
            self.assertEqual(profiles.SRC_ENV, profiles.source_of("PROFILE_TEST_A"))
            self.assertEqual(profiles.SRC_PROFILE, profiles.source_of("PROFILE_TEST_B"))
            # 没被任何文件提到 -> 内置默认（而不是「未知」）
            self.assertEqual(profiles.SRC_DEFAULT, profiles.source_of("PROFILE_TEST_ZZZ"))
        profiles.set_source("PROFILE_TEST_B", profiles.SRC_RUNTIME)
        self.assertEqual(profiles.SRC_RUNTIME, profiles.source_of("PROFILE_TEST_B"))

    def test_missing_keys_lists_only_absent_channel_keys(self):
        _write(self.root / ".env", "")
        # 空值也算「写了」——显式清空是有意为之（local-only 档靠它关掉云端）
        _write(self.root / "config" / "p1.env",
               "MEMAGENT_CLOUD_API_KEY=\nMEMAGENT_LOCAL_LLM=0\n")
        missing = profiles.missing_keys("p1")
        self.assertNotIn("MEMAGENT_CLOUD_API_KEY", missing)
        self.assertNotIn("MEMAGENT_LOCAL_LLM", missing)
        self.assertIn("MEMAGENT_CLOUD_URL", missing)
        self.assertEqual([], profiles.missing_keys(""))
        # 反向核对：把「写了的」加回去应当刚好覆盖通道键全集（不多不少，防表漂移）
        self.assertEqual(set(profiles.CHANNEL_KEYS),
                         set(missing) | {"MEMAGENT_CLOUD_API_KEY", "MEMAGENT_LOCAL_LLM"})


class ScanArgvTest(unittest.TestCase):
    def test_space_and_equals_forms(self):
        for argv in (["--profile", "local", "test"], ["test", "--profile", "local"]):
            with self.subTest(argv=argv), _clean_env({}):
                self.assertEqual("local", profiles.scan_argv_for_profile(argv))
                self.assertEqual("local", os.environ["MEMAGENT_PROFILE"])
        with _clean_env({}):
            self.assertEqual("cloud", profiles.scan_argv_for_profile(["--profile=cloud"]))
            self.assertEqual("cloud", os.environ["MEMAGENT_PROFILE"])

    def test_no_profile_flag_returns_none(self):
        for argv in ([], ["test"], ["status"], ["--profile"]):
            with self.subTest(argv=argv), _clean_env({}):
                self.assertIsNone(profiles.scan_argv_for_profile(argv))
                self.assertNotIn("MEMAGENT_PROFILE", os.environ)

    def test_positional_args_mentioning_profile_are_not_misread(self):
        argv = ["add", "用 --profile 切换档位", "--profiles", "x", "profile=local"]
        with _clean_env({}):
            self.assertIsNone(profiles.scan_argv_for_profile(argv))
            self.assertNotIn("MEMAGENT_PROFILE", os.environ)


class AvailableProfilesTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        patcher = mock.patch.object(profiles, "BASE_DIR", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_only_env_files_and_sorted(self):
        _write(self.root / "config" / "p2.env", "A=1\n")
        _write(self.root / "config" / "p1.env", "A=1\n")
        _write(self.root / "config" / "p1.env.example", "A=1\n")   # 模板不算档
        _write(self.root / "config" / "notes.txt", "无关文件\n")
        self.assertEqual(["p1", "p2"], profiles.available_profiles())

    def test_missing_config_dir_is_empty_list(self):
        self.assertEqual([], profiles.available_profiles())


class LocalHeadersTest(unittest.TestCase):
    """本地通道鉴权头：配了 key 才带 Authorization（无 key 时行为与旧版一致）。"""

    def test_key_present_adds_bearer(self):
        with mock.patch.object(settings, "LM_STUDIO_API_KEY", "sk-lm-sentinel-123456"):
            headers = LocalStudioClient()._headers()
        self.assertEqual("Bearer sk-lm-sentinel-123456", headers["Authorization"])
        self.assertEqual("application/json", headers["Content-Type"])

    def test_key_absent_omits_authorization(self):
        with mock.patch.object(settings, "LM_STUDIO_API_KEY", ""):
            headers = LocalStudioClient()._headers()
        self.assertEqual({"Content-Type": "application/json"}, headers)


class LocalEmbedSwitchTest(unittest.TestCase):
    """LOCAL_EMBED 开关：本地无嵌入能力时不许占住嵌入槽（阈值分档靠它守）。

    为什么值得单测：这个开关不是在挑选手，而是在保护 embed_backend() 的
    诚实性——本地 client 占槽会让它误报 "local"，检索侧随之取 dense 档门槛
    （0.55/0.65），而实际跑的是 64 维哈希（该取 0.30 档）。两条断言分别锁
    「默认仍含本地」（不破坏旧行为）与「关掉后干净移除」。
    """

    def _candidates(self, local_embed: bool, embed_key: str = "sk-embed-test",
                    chat_key: str = "sk-chat-test"):
        """构造嵌入候选；两个 key 都显式注入，避免读到宿主机 .env 的真实值。

        注意 CloudClient.__init__ 有宽进回落：`api_key or settings.CLOUD_API_KEY`
        （cloud_client.py:103）——嵌入 key 留空时会拿聊天 key 去打嵌入端点。
        chat_key 单独可控才能把「真没配」与「回落到聊天 key」两种情形分开断言。
        """
        from memagent.adapters import llm
        with mock.patch.object(settings, "LOCAL_EMBED", local_embed), \
             mock.patch.object(settings, "CLOUD_EMBED_API_KEY", embed_key), \
             mock.patch.object(settings, "CLOUD_API_KEY", chat_key):
            return llm._embed_candidates()

    def test_local_included_by_default(self):
        """默认 LOCAL_EMBED=True：本地客户端仍在候选首位（旧行为逐字保留）。"""
        cands = self._candidates(True)
        self.assertIsInstance(cands[0], LocalStudioClient)

    def test_local_removed_when_disabled(self):
        """LOCAL_EMBED=False：本地客户端彻底不进候选，云端嵌入顶上首位。"""
        cands = self._candidates(False)
        self.assertFalse([c for c in cands if isinstance(c, LocalStudioClient)])
        self.assertTrue(cands, "关掉本地后云端嵌入必须在候选里（否则只剩哈希兜底）")

    def test_embed_key_falls_back_to_chat_key(self):
        """嵌入 key 留空时回落聊天 key（cloud_client.py:103 的既有宽进语义，锁住别被当 bug 改掉）。"""
        cands = self._candidates(False, embed_key="", chat_key="sk-chat-fallback")
        self.assertTrue(cands)
        self.assertEqual("sk-chat-fallback", cands[0].api_key)

    def test_other_service_requires_its_own_key(self):
        with mock.patch.object(settings, "CLOUD_URL", "https://chat.example/v1"), \
             mock.patch.object(settings, "CLOUD_EMBED_URL", "https://embed.example/v1"):
            self.assertEqual([], self._candidates(False, embed_key="", chat_key="test-chat"))
            self.assertEqual(
                "test-embed", self._candidates(False, embed_key="test-embed", chat_key="test-chat")[0].api_key)

    def test_no_cloud_configured_yields_empty(self):
        """两个 key 都空 = 云端确实没配：候选为空 → 明确退哈希，绝不空撞网络。"""
        self.assertEqual([], self._candidates(False, embed_key="", chat_key=""))


class LocalLlmSwitchTest(unittest.TestCase):
    """LOCAL_LLM 开关：让 chat/maint 彻底不碰本机 LM Studio。

    为什么值得单测：候选顺序是「本地优先」，只要 LM Studio 在跑就一定抢到槽，而此前
    没有任何办法关掉它（LOCAL_EMBED 只管嵌入通道）。开关失效的后果是：用户以为已经
    切到云端，实际仍在本地推理——GPU 照样被占满（这就是要关它的动机），且质量与
    预期不符，且从界面上看不出来。
    """

    def _cands(self, local_llm: bool):
        from memagent.adapters import llm
        with mock.patch.object(settings, "LOCAL_LLM", local_llm), \
             mock.patch.object(settings, "CLOUD_API_KEY", "sk-chat-test"), \
             mock.patch.object(settings, "CLOUD_MAINT_API_KEY", "sk-maint-test"):
            return llm._chat_candidates(), llm._maint_candidates()

    def test_local_included_by_default(self):
        """默认 LOCAL_LLM=True：本地仍在 chat/maint 候选首位（旧行为逐字保留）。"""
        chat, maint = self._cands(True)
        self.assertIsInstance(chat[0], LocalStudioClient)
        self.assertIsInstance(maint[0], LocalStudioClient)

    def test_local_removed_when_disabled(self):
        """LOCAL_LLM=False：chat 与 maint 候选都不含本地客户端（一个本地请求都不发）。"""
        chat, maint = self._cands(False)
        for name, cands in (("chat", chat), ("maint", maint)):
            self.assertFalse([c for c in cands if isinstance(c, LocalStudioClient)],
                             f"{name} 通道仍含本地客户端：开关没生效，GPU 仍会被占")

    def test_cloud_stands_in_when_local_disabled(self):
        """关本地不等于关 LLM：云端必须顶上，否则整条生成通道静默降级成规则应答。"""
        chat, maint = self._cands(False)
        self.assertTrue(chat, "关掉本地后 chat 候选为空：会静默降级成规则应答")
        self.assertTrue(maint, "关掉本地后 maint 候选为空：巩固/蒸馏会静默降级")


class ProfileCreateDeleteTest(unittest.TestCase):
    """config_ops 的档级操作：新建（可带模板）/ 删除，以及**档名校验**。

    档名会直接拼进文件名，所以校验必须是白名单——`../evil`、`a/b`、`CON` 这类必须在
    写盘之前就被拒。这是本仓唯一一处「用户输入 -> 文件名」的转换，边界值得锁死。
    """

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        (self.root / "config").mkdir()
        patcher = mock.patch.object(profiles, "BASE_DIR", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_create_writes_complete_snapshot_with_switches(self):
        """新建档 = 完整快照：手写最容易漏的两个开关当然要在，**机密也在**。

        「含机密」是独立语义的必然结果（2026-09-16 重修）：档不再叠加根 `.env`，
        Key 不写进来这一档就没有 Key。旧版刻意不写（靠回落根 .env），代价正是
        「档不独立」——两件事只能选一件，这里选了独立。
        """
        from memagent import config_ops
        r = config_ops.create_profile("mine")
        self.assertTrue(r["ok"], r)
        self.assertIn("mine", r["profiles"])
        self.assertEqual([], r["missing_keys"], "新建的档应当是完整快照")
        text = (self.root / "config" / "mine.env").read_text(encoding="utf-8")
        # 手写档最容易漏、漏了最难查的就是这两个开关（决定跑不跑本机模型）
        self.assertIn("MEMAGENT_LOCAL_LLM=", text)
        self.assertIn("MEMAGENT_LOCAL_EMBED=", text)
        self.assertIn("MEMAGENT_DATA_DIR=", text)
        # 数据目录也属通道键（换嵌入模型必须换库），完整快照里要显式写出来
        self.assertEqual([], profiles.missing_keys("mine"))
        old = settings.CLOUD_API_KEY
        settings.CLOUD_API_KEY = "sk-copied-on-purpose"
        try:
            config_ops.create_profile("mine2")
            self.assertIn("sk-copied-on-purpose",
                          (self.root / "config" / "mine2.env").read_text(encoding="utf-8"))
        finally:
            settings.CLOUD_API_KEY = old

    def test_create_rejects_unsafe_or_duplicate_names(self):
        from memagent import config_ops
        for bad in ("", "   ", "../evil", "a/b", "a\\b", "CON", "nul", "x" * 25, "a b"):
            r = config_ops.create_profile(bad)
            self.assertFalse(r["ok"], f"{bad!r} 必须被拒绝")
            self.assertTrue(r["error"])
        self.assertTrue(config_ops.create_profile("dup")["ok"])
        self.assertIn("已存在", config_ops.create_profile("dup")["error"])

    def test_create_from_existing_profile_copies_bytes_verbatim(self):
        """模板复制必须**逐字节**一致。

        为什么专门锁字节而不是比对文本：现有档是 CRLF 行尾（实测 config/cloud.env 通篇
        CRLF），若用文本模式读写会被规范成 LF——「说了原样复制却不是原样」，且这种差异
        在 diff 里一眼看不出原因。
        """
        from memagent import config_ops
        raw = b"# comment line\r\nA=1\r\nB=x=y\r\n"
        (self.root / "config" / "src.env").write_bytes(raw)
        r = config_ops.create_profile("cpy", base="src")
        self.assertTrue(r["ok"], r)
        self.assertEqual(raw, (self.root / "config" / "cpy.env").read_bytes(),
                         "模板复制不是逐字节一致（行尾被规范化了）")
        self.assertIn("不存在", config_ops.create_profile("z", base="nope")["error"])

    def test_delete_removes_file_but_refuses_active_and_missing(self):
        from memagent import config_ops
        config_ops.create_profile("gone")
        old = settings.ACTIVE_PROFILE
        try:
            settings.ACTIVE_PROFILE = "gone"
            r = config_ops.delete_profile("gone")
            self.assertFalse(r["ok"], "正在生效的档不该被删掉")
            self.assertIn("正在生效", r["error"])
            self.assertTrue((self.root / "config" / "gone.env").is_file())
            settings.ACTIVE_PROFILE = ""
            self.assertTrue(config_ops.delete_profile("gone")["ok"])
            self.assertFalse((self.root / "config" / "gone.env").exists())
            self.assertIn("不存在", config_ops.delete_profile("gone")["error"])
        finally:
            settings.ACTIVE_PROFILE = old


class SaveTargetTest(unittest.TestCase):
    """保存写到「当前这一份文件」——本次重修最关键的行为变更。

    旧实现一律写根 `.env`，而写入值是**当前生效值**：正处于某个档上按保存，等于把那个
    档的值烧进根 `.env`，默认档被无声改掉（本仓真实发生过：根 `.env` 里留下了本该只属于
    本地模型实验的 `CLOUD_URL=http://127.0.0.1:1234/v1` 与 `prism-ml/bonsai-27b`）。
    """

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        _write(self.root / ".env", "# 根 .env 原文\nMEMAGENT_CLOUD_URL=https://root.example/v1\n")
        _write(self.root / "config" / "p1.env", "MEMAGENT_CLOUD_MODEL=only-in-profile\n")
        patcher = mock.patch.object(profiles, "BASE_DIR", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)
        self._saved = settings.ACTIVE_PROFILE
        self.addCleanup(setattr, settings, "ACTIVE_PROFILE", self._saved)

    def test_save_writes_profile_file_and_leaves_root_env_alone(self):
        from memagent import config_ops
        before = (self.root / ".env").read_text(encoding="utf-8")
        settings.ACTIVE_PROFILE = "p1"
        res = config_ops.save_env({})
        self.assertTrue(res["ok"], res)
        self.assertEqual("profile", res["kind"])
        self.assertEqual(str(self.root / "config" / "p1.env"), res["path"])
        self.assertEqual(before, (self.root / ".env").read_text(encoding="utf-8"),
                         "在档上保存却动了根 .env：默认档会被无声改掉（旧 bug 回归）")
        self.assertIn("MEMAGENT_CLOUD_MODEL=",
                      (self.root / "config" / "p1.env").read_text(encoding="utf-8"))

    def test_save_without_profile_targets_root_env(self):
        from memagent import config_ops
        settings.ACTIVE_PROFILE = ""
        res = config_ops.save_env({})
        self.assertTrue(res["ok"], res)
        self.assertEqual("root", res["kind"])
        self.assertEqual(str(self.root / ".env"), res["path"])

    def test_snapshot_reports_file_value_apart_from_runtime(self):
        """`file_value`（文件里的）与 `value`（运行中的）必须分别可得。

        为什么值得锁死：Web 设置页保存后若只拿 `value` 刷新，刚写进文件的模型名会被
        运行中的旧值弹回去——用户看到「界面变回去了」，于是判定「写不进 .env」。
        2026-09-17 实测复现（用户原话「切换后无法写入 env 文件」，而文件其实早写对了）。
        """
        from memagent import config_ops
        settings.ACTIVE_PROFILE = ""
        old = settings.CLOUD_MODEL
        self.addCleanup(setattr, settings, "CLOUD_MODEL", old)
        settings.CLOUD_MODEL = "model-in-runtime"
        res = config_ops.save_env({"CLOUD_MODEL": "model-in-file"})
        self.assertTrue(res["ok"], res)
        snap = config_ops.snapshot()
        f = [x for x in snap["fields"] if x["attr"] == "CLOUD_MODEL"][0]
        self.assertEqual("model-in-file", f["file_value"], "文件里的值没暴露出来")
        self.assertEqual("model-in-runtime", f["value"], "运行中的值被文件值覆盖了")
        self.assertTrue(f["file_has"])

    def test_apply_never_writes_a_masked_secret(self):
        """掩码串 = 界面上的**显示值**。收下就等于把 Key 毁成 `sk-***abcd`：
        此后每个请求 401，而配置文件看起来「有值」——最坏的一类故障（无报错、无痕迹）。

        save 路径早有这条保护，apply 路径原先漏了；本条把两个入口钉齐。
        """
        from memagent import config_ops
        old_cloud = settings.CLOUD_API_KEY
        old_lm = settings.LM_STUDIO_API_KEY
        self.addCleanup(setattr, settings, "CLOUD_API_KEY", old_cloud)
        self.addCleanup(setattr, settings, "LM_STUDIO_API_KEY", old_lm)
        settings.CLOUD_API_KEY = "sk-real-key-1234567890"
        r = config_ops.apply_fields({"CLOUD_API_KEY": "sk-***7890",
                                     "LM_STUDIO_API_KEY": "(未配置)"})
        self.assertEqual([], r["applied"], "掩码串被当成新值应用了")
        self.assertEqual("sk-real-key-1234567890", settings.CLOUD_API_KEY)
        # 真值照收（不能因为防掩码把正常写入也挡掉）
        r2 = config_ops.apply_fields({"LM_STUDIO_API_KEY": "sk-another-real-key"})
        self.assertEqual(["LM_STUDIO_API_KEY"], r2["applied"])
        self.assertEqual("sk-another-real-key", settings.LM_STUDIO_API_KEY)

    def test_save_refuses_when_active_profile_file_missing(self):
        """生效档文件不存在时**拒绝**保存，而不是悄悄退回根 .env——「想存 A 却写进 B」
        比「存不下」难查得多。"""
        from memagent import config_ops
        settings.ACTIVE_PROFILE = "查无此档"
        res = config_ops.save_env({})
        self.assertFalse(res["ok"])
        self.assertEqual("profile_missing", res["reason"])
        self.assertEqual(404, {"profile_missing": 404}.get(res["reason"]))


class FillProfileTest(unittest.TestCase):
    """补全档：只在末尾追加缺键，原有内容与注释一字不动（手写注释是本仓最贵的资产）。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        _write(self.root / ".env", "")
        patcher = mock.patch.object(profiles, "BASE_DIR", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_fill_appends_missing_keys_and_keeps_original_text(self):
        from memagent import config_ops
        original = "# 手写注释：这个 URL 是内网网关\nMEMAGENT_CLOUD_URL=http://gw.internal/v1\n"
        _write(self.root / "config" / "p1.env", original)
        res = config_ops.fill_profile("p1")
        self.assertTrue(res["ok"], res)
        text = (self.root / "config" / "p1.env").read_text(encoding="utf-8")
        self.assertTrue(text.startswith(original), "补全改动了原文（注释/已有键必须原样保留）")
        self.assertIn("# ---- 以下键由「补全」自动追加", text)
        self.assertIn("MEMAGENT_LOCAL_LLM=", text)
        self.assertEqual([], res["missing_keys"], "补全后应当不再缺键")

    def test_fill_is_noop_when_profile_is_complete(self):
        from memagent import config_ops
        self.assertTrue(config_ops.create_profile("full")["ok"])
        res = config_ops.fill_profile("full")
        self.assertTrue(res["ok"], res)
        self.assertEqual([], res["added"])

    def test_fill_rejects_missing_and_unsafe_names(self):
        from memagent import config_ops
        self.assertEqual("missing", config_ops.fill_profile("nope")["reason"])
        self.assertEqual("invalid_name", config_ops.fill_profile("../x")["reason"])

    def test_fill_uses_builtin_default_for_explicitly_closed_channels(self):
        """总闸被显式清空的通道，其配套键按**内置默认**补，不照抄当前生效值。

        为什么：一个「纯本地」档（三处 key 写成空来关掉云端）被补全时，若把别的档的
        `MEMAGENT_CLOUD_MODEL=prism-ml/bonsai-27b` 抄进去，虽然不生效（key 是空的），
        但读文件的人会以为这一档配了云端——本仓真踩过。
        """
        from memagent import config_ops
        _write(self.root / "config" / "off.env", "MEMAGENT_CLOUD_API_KEY=\n")
        old = settings.CLOUD_MODEL
        settings.CLOUD_MODEL = "someone-elses-model"
        try:
            res = config_ops.fill_profile("off")
        finally:
            settings.CLOUD_MODEL = old
        self.assertTrue(res["ok"], res)
        text = (self.root / "config" / "off.env").read_text(encoding="utf-8")
        self.assertNotIn("someone-elses-model", text,
                         "被显式关闭的云端通道，配套键抄了当前生效值（会误导读者）")
        self.assertIn("MEMAGENT_CLOUD_MODEL=" + config_ops.PROFILE_FALLBACK["MEMAGENT_CLOUD_MODEL"],
                      text)


class ApplyProfileTest(unittest.TestCase):
    """热切档：只读那一份档文件，缺键回落**内置默认**（不是根 .env）。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        _write(self.root / ".env", "MEMAGENT_CLOUD_URL=https://root.example/v1\n")
        _write(self.root / "config" / "p1.env", "MEMAGENT_CLOUD_MODEL=in-profile\n")
        patcher = mock.patch.object(profiles, "BASE_DIR", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)
        self._saved = settings.ACTIVE_PROFILE
        self.addCleanup(setattr, settings, "ACTIVE_PROFILE", self._saved)

    def test_absent_key_falls_back_to_builtin_default_not_root_env(self):
        from memagent import config_ops
        old = settings.CLOUD_URL
        self.addCleanup(setattr, settings, "CLOUD_URL", old)
        res = config_ops.apply_profile("p1")
        self.assertTrue(res["ok"], res)
        self.assertEqual("in-profile", settings.CLOUD_MODEL)
        self.assertEqual(config_ops.PROFILE_FALLBACK["MEMAGENT_CLOUD_URL"],
                         settings.CLOUD_URL,
                         "缺键回落到根 .env 了：档就不独立（切档结果随根 .env 变化）")
        self.assertIn("MEMAGENT_CLOUD_URL", res["missing_keys"])
        self.assertEqual(profiles.SRC_DEFAULT, profiles.source_of("MEMAGENT_CLOUD_URL"))
        self.assertEqual(profiles.SRC_PROFILE, profiles.source_of("MEMAGENT_CLOUD_MODEL"))

    def test_missing_profile_is_reported_not_silently_accepted(self):
        from memagent import config_ops
        res = config_ops.apply_profile("查无此档")
        self.assertFalse(res["ok"])
        self.assertEqual("missing", res["reason"])


class LocalOnlyProfileTest(unittest.TestCase):
    """纯本地档（config/local-only.env）的核心保证：云端三处 key 清空后一个请求都不发。

    本档靠「把 CLOUD_/MAINT_/CLOUD_EMBED_ 三处 key 置空」关闭云端——只要有一处回落
    （CloudClient.__init__ 是 `api_key or settings.CLOUD_API_KEY`），请求就会漏到云端，
    而本档的用户动机恰恰是「内容不出本机」。故三通道候选都要断言无 CloudClient。
    """

    def test_cleared_keys_disable_all_cloud_candidates(self):
        from memagent.adapters import llm
        from memagent.adapters.llm.cloud_client import CloudClient

        # LOCAL_LLM 也必须显式 mock：宿主机根 .env 可能设了 MEMAGENT_LOCAL_LLM=0
        # （那台机器不想让 LM Studio 占 GPU）。不 mock 就会把宿主机配置读进来把这例
        # 打红——本档的语义是「档文件里开了本地」，与宿主机怎么配无关。
        # 注意：反斜杠续行的表达式里不能夹注释，所以说明只能写在 with 之前。
        with mock.patch.object(settings, "CLOUD_API_KEY", ""), \
             mock.patch.object(settings, "CLOUD_MAINT_API_KEY", ""), \
             mock.patch.object(settings, "CLOUD_EMBED_API_KEY", ""), \
             mock.patch.object(settings, "LOCAL_EMBED", True), \
             mock.patch.object(settings, "LOCAL_LLM", True):
            for kind, cands in (("chat", llm._chat_candidates()),
                                ("maint", llm._maint_candidates()),
                                ("embed", llm._embed_candidates())):
                clouds = [c for c in cands if isinstance(c, CloudClient)]
                self.assertEqual([], clouds, f"{kind} 通道仍存在云端候选：key 回落没被堵住")
                self.assertTrue(cands, f"{kind} 通道应保留本地候选")


if __name__ == "__main__":
    unittest.main()
