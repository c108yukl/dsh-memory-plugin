"""E7 置信阈值标定工具（P1-2 维护工具，只读零写库）——给所有者出数据，定值由人裁决。

为什么需要（docs/REMEDIATION-PLAN.md §P1-2）：RETRIEVAL_CONFIDENT_BAR_DENSE=0.70
按 2026-08 实测跨主题噪声底 0.56~0.64 标定，当前真实库的跨主题噪声命中已达
0.72~0.77——meta.uncertain 在 dense 档永不触发，元认知静默失效（系统自信地
返回不相关结果）。且 P1-1 刚改过 semantic 融合公式（三项式），uncertain 判定
用的是融合分（retriever.retrieve 第 6 步 `h.score >= bar`），分数含义已变，
标定正当其时。

标定原则（已批准）：阈值 ≈ 跨主题噪声分布 P99 × 1.05，且必须显著低于已知
相关查询的命中分（历史实测相关查询 ~0.87，V1.5.1；注意该实测先于 P1-1，
新公式下需重估）。本工具只产出分布与建议值，**不改任何阈值**——定值是
所有者人工裁决的事。

用法（在项目根目录）：
    python evals/calibrate_bar.py                # 默认 settings.DB_PATH，全部探针
    python evals/calibrate_bar.py --db PATH      # 指定库（仍只读）
    python evals/calibrate_bar.py --probes 8     # 只取前 8 条探针（探针太少时
                                                 # 分布不稳，输出会带样本不足警告）

关于 --seed：本工具全程无随机性——探针是硬编码常量、遍历顺序确定、余弦与
百分位是纯函数，同库同后端两次运行结果逐位一致。诚实地讲，没有可设的种子，
故不提供该参数。

零写库承诺：连接用 SQLite 只读 URI（mode=ro）+ PRAGMA query_only 双保险；
不走 SqliteStore（那会建表/补列/提交，属于写操作）；不写 meta 审计。任何
路径下（含报错退出）都不碰库文件。

探针失败语义：llm.embed 网络失败时会静默降级哈希兜底（64 维，维度可区分），
对 dense 档标定而言这是「探针失败」而非可用数据——全部探针失败/降级时以
非零退出码 + 明确报错结束，绝不拿哈希向量冒充 dense 分布。

本工具维护性运行（所有者手里才连真实库）；开发/测试一律临时库 + mock 嵌入
（tests/unit/test_calibrate_bar.py），绝不触碰 data/ 下真实库。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import sys
from pathlib import Path

# 直跑引导（python evals/calibrate_bar.py 时 sys.path[0] 是 evals/ 而非项目根）：
# 把项目根（memagent 包的上一级）插到检索路径最前，任意 cwd 下都能独立运行。
# 以 evals.calibrate_bar 被导入时（tests/unit/test_calibrate_bar.py）本段无害。
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from memagent import settings  # noqa: E402  （sys.path 引导之后再导入包内模块）
from memagent.adapters import llm  # noqa: E402
from memagent.core.vectors import cosine  # noqa: E402
from memagent.retrieval.retriever import _semantic_evidence_component, confident_bar  # noqa: E402

# ---- 跨主题探针（硬编码常量保证可复现，不随机生成）----
# 取材互不相关的领域：天气/菜谱/法律/医学/体育/音乐/地理/编程/历史/理财/
# 宠物/摄影/交通/园艺。对「个人记忆库」而言它们理应全部是无关查询——探针与
# 库内每条可检索嵌入的余弦构成跨主题噪声分布，正是 uncertain 判定要压住的底。
PROBES: list[str] = [
    "明天台风登陆沿海城市的风力会有几级",        # 天气
    "红烧肉怎么做才能肥而不腻",                # 菜谱
    "劳动合同试用期被辞退能要求什么赔偿",        # 法律
    "偏头痛反复发作应该挂什么科做检查",          # 医学
    "马拉松比赛前一周如何调整训练量",            # 体育
    "小提琴揉弦的手型要怎么练习",              # 音乐
    "安第斯山脉横跨哪几个国家",                # 地理
    "Python 里深拷贝和浅拷贝的区别是什么",      # 编程
    "丝绸之路最早开通于哪个朝代",              # 历史
    "基金定投和一次性买入各有什么优劣",          # 理财
    "猫咪疫苗加强针一般间隔多久打一次",          # 宠物
    "黑白胶片摄影的显影步骤是怎样的",            # 摄影
    "地铁早高峰限流一般从几点开始",            # 交通
    "多肉植物夏天休眠期要怎么浇水",            # 园艺
]

# 输出分位档位（P50/P75/P90/P95/P99 + max）与建议值倍率：阈值 ≈ 噪声 P99 × 1.05
P_LEVELS: tuple[int, ...] = (50, 75, 90, 95, 99)
SUGGEST_FACTOR = 1.05
# 可比嵌入行下限：低于该值分布不稳（小库噪声样本少，P99 估计方差大），建议值仅供参考
MIN_ROWS = 20
# 历史实测相关查询命中分（V1.5.1，2026-08）：建议值须显著低于该线才可用。
# 仅作输出参照——该实测先于 P1-1 公式变更，所有者应重跑相关查询复核后再定值。
RELATED_HIT_REFERENCE = 0.87

EXIT_OK = 0
EXIT_PROBE_FAIL = 2      # 全部探针嵌入失败/降级（网络不可用等）
EXIT_NO_SAMPLES = 3      # 嵌入可用但库内无可比样本（空库/维度全不符）


def percentile(values: list[float], p: float) -> float:
    """线性插值百分位（与 numpy 默认 'linear' 同法）：idx = (n-1)·p/100。

    纯函数，测试用已知分布锁定（tests/unit/test_calibrate_bar.py）。
    """
    if not values:
        raise ValueError("空序列没有百分位")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    idx = (len(ordered) - 1) * (p / 100.0)
    lo, hi = math.floor(idx), math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def summarize(values: list[float]) -> dict[str, float]:
    """分布摘要：P50/P75/P90/P95/P99/max + 样本数（供打印与测试断言）。"""
    out = {f"p{p}": percentile(values, p) for p in P_LEVELS}
    out["max"] = max(values)
    out["n"] = float(len(values))
    return out


def fused_reference(sim: float) -> float:
    """P1-1 新公式下的 semantic 融合分参照（保守上界）。

    为什么要有这一列：uncertain 判定（retriever 第 6 步）比较的是融合分
    `h.score >= bar`，不是裸余弦——标定必须对齐判定量纲，否则阈值与被判定
    的数不在一个空间里。按 retriever.retrieve 第 2 步三项式代入
    conf=1.0、evidence 顶格（log 饱和上限，任何 ≥5 次真实观测都满格 1.0），
    得到「该相似度的样本在融合分口径下最高能到多少」的保守上界：
        fused = VECTOR_WEIGHT×sim + SEMANTIC_CONF_WEIGHT×1.0
                + SEMANTIC_EVIDENCE_WEIGHT×1.0
    权重全部从 settings 读取（不硬编码），evidence 顶格值用检索器同款
    _semantic_evidence_component 推出（大计数必达饱和），公式漂移时自动跟随。
    """
    evidence_top = _semantic_evidence_component(10 ** 9)  # log1p 饱和值恒为 1.0
    return (settings.VECTOR_WEIGHT * sim
            + settings.SEMANTIC_CONF_WEIGHT * 1.0
            + settings.SEMANTIC_EVIDENCE_WEIGHT * evidence_top)


def open_readonly(db_path: str) -> sqlite3.Connection:
    """只读打开：URI mode=ro + query_only 双保险。文件不存在即报错，绝不创建。

    不走 SqliteStore——那会 executescript 建表、补列、commit，对真实库是
    写操作（红线）。mode=ro 下 sqlite 拒绝任何写事务；query_only 再挡一层
    （连会话内的临时写都拒绝），两道锁合起来兜住「零写库」承诺。
    """
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"数据库不存在：{db_path}")
    uri = Path(os.path.abspath(db_path)).as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    return conn


def load_embeddings(conn: sqlite3.Connection, expected_dim: int,
                    ) -> tuple[list[tuple[str, int, list[float]]], dict]:
    """读库内全部可检索（RETRIEVABLE_STATUSES）episodic/semantic 嵌入。

    维度过滤：embedding JSON 解析后长度 ≠ expected_dim（bge-m3 为 1024 维）
    的行跳过并计数——旧哈希兜底行（EMBED_FALLBACK_DIM=64 维）混入属历史
    遗留，它们不参与 dense 档分布，输出里要有明确说明。空嵌入（'[]'）与
    解析失败的行同样跳过并计数。返回 (行列表, 统计)。
    """
    stats = {"scanned": 0, "dim_mismatch": 0, "bad_json": 0, "empty": 0,
             "hash_rows": 0, "dims_skipped": {}}
    rows: list[tuple[str, int, list[float]]] = []
    placeholders = ",".join("?" * len(settings.RETRIEVABLE_STATUSES))
    for table in ("episodic", "semantic"):
        cur = conn.execute(
            f"SELECT id, embedding FROM {table} WHERE status IN ({placeholders})",
            tuple(settings.RETRIEVABLE_STATUSES))
        for row in cur.fetchall():
            stats["scanned"] += 1
            raw = row["embedding"]
            try:
                vec = json.loads(raw) if raw else []
            except (ValueError, TypeError):
                stats["bad_json"] += 1
                continue
            if not vec:
                stats["empty"] += 1
                continue
            if len(vec) != expected_dim:
                stats["dim_mismatch"] += 1
                stats["dims_skipped"][len(vec)] = stats["dims_skipped"].get(len(vec), 0) + 1
                if len(vec) == settings.EMBED_FALLBACK_DIM:
                    stats["hash_rows"] += 1
                continue
            rows.append((table, row["id"], vec))
    return rows, stats


def collect_similarities(probe_vecs: list[list[float]],
                         row_vecs: list[list[float]]) -> list[float]:
    """跨主题相似度样本：每条探针对每条可比嵌入算余弦（探针 × 行 个样本）。"""
    return [cosine(pv, rv) for pv in probe_vecs for rv in row_vecs]


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def _print_report(out, db_path: str, probe_total: int, probe_ok: int,
                  probe_failed: int, probe_degraded: int, rows, stats: dict,
                  sims: list[float], probe_builtin: int) -> None:
    """打印标定报告（stdout）。所有数值直出，不做任何阈值修改。"""
    cos_stats = summarize(sims)
    fused_stats = summarize([fused_reference(s) for s in sims])
    backend = llm.embed_backend()  # 探针已 embed 过，探测缓存必已反映实际后端
    bar_actual = confident_bar()
    bar_dense = settings.RETRIEVAL_CONFIDENT_BAR_DENSE
    suggested = round(cos_stats["p99"] * SUGGEST_FACTOR, 2)
    suggested_fused = round(fused_stats["p99"] * SUGGEST_FACTOR, 2)

    out.write("== memory-agent 检索置信阈值标定（P1-2 维护工具；全程只读，零写库） ==\n")
    out.write(f"数据库        : {db_path}（只读 URI 打开）\n")
    out.write(f"嵌入后端      : {backend}（llm.embed 探测缓存实测）\n")
    scope = (f"（内置共 {probe_builtin} 条，本次取前 {probe_total} 条）"
             if probe_total < probe_builtin else "")
    out.write(f"探针          : {probe_ok}/{probe_total} 成功{scope}"
              f"（失败 {probe_failed}，降级哈希兜底 {probe_degraded}）\n")
    dim_note = ""
    if stats["dim_mismatch"]:
        dims = "、".join(f"{d} 维→{n} 行" for d, n in sorted(stats["dims_skipped"].items()))
        dim_note = f"（{dims}）"
    out.write(f"库内候选      : 可比嵌入 {len(rows)} 行（扫描 {stats['scanned']} 行）\n")
    out.write(f"  跳过        : 维度不符 {stats['dim_mismatch']} 行{dim_note}")
    if stats["hash_rows"]:
        out.write(f"，其中 {stats['hash_rows']} 行为 "
                  f"{settings.EMBED_FALLBACK_DIM} 维旧哈希兜底行（历史遗留，"
                  f"不参与 dense 档分布）")
    out.write(f"；空嵌入 {stats['empty']} 行；解析失败 {stats['bad_json']} 行\n")
    out.write(f"样本数        : {len(sims)}（探针 × 可比行）\n")
    out.write("\n分位    跨主题余弦相似度    融合分参照*\n")
    for key, label in (("p50", "P50"), ("p75", "P75"), ("p90", "P90"),
                       ("p95", "P95"), ("p99", "P99"), ("max", "max")):
        out.write(f"{label:<6}  {_fmt(cos_stats[key])}              "
                  f"{_fmt(fused_stats[key])}\n")
    out.write("\n当前 RETRIEVAL_CONFIDENT_BAR_DENSE = "
              f"{bar_dense}\n")
    out.write(f"confident_bar() 实际取值           = {bar_actual}"
              f"（后端 {backend}）\n")
    out.write(f"建议阈值（余弦 P99 × {SUGGEST_FACTOR}，保留两位）  = {suggested}\n")
    out.write(f"  判定量纲参照：融合分参照 P99 × {SUGGEST_FACTOR} = {suggested_fused}"
              "（uncertain 比较的是融合分，定值时两列对照着看）\n")
    out.write(f"  相关查询参照：历史实测命中 ~{RELATED_HIT_REFERENCE}（V1.5.1，"
              "先于 P1-1 公式变更，建议重跑相关查询复核）——建议值须显著低于该线\n")
    if bar_dense < fused_stats["p99"]:
        out.write(f"⚠ 当前 dense 档阈值 {bar_dense} 低于跨主题噪声的融合分参照 P99 "
                  f"{_fmt(fused_stats['p99'])}：≥1% 的跨主题噪声样本在判定量纲下"
                  "不低于阈值——meta.uncertain 在 dense 档几乎不会触发（元认知静默"
                  "失效）。本工具即为该缺陷出数据，定值由所有者裁决\n")
    if suggested > 1.0:
        out.write("⚠ 建议值 >1.0：分布含极高分样本（疑似库内近重复内容），"
                  "先排查再定值\n")
    if len(rows) < MIN_ROWS:
        out.write(f"⚠ 样本不足：可比嵌入行仅 {len(rows)} 行（< {MIN_ROWS}），"
                  "分布不稳定，建议值仅供参考\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="E7 检索置信阈值标定（只读工具：出数据，不改阈值）")
    parser.add_argument("--db", default=settings.DB_PATH,
                        help="SQLite 库路径（默认 settings.DB_PATH；始终只读打开）")
    parser.add_argument("--probes", type=int, default=None,
                        help="取前 N 条内置探针（默认全部 14 条；无 --seed："
                             "探针硬编码且全程无随机性）")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """返回进程退出码：0 成功 / 2 全部探针失败（网络等）/ 3 库内无可比样本。"""
    args = parse_args(argv)
    probes = list(PROBES)
    if args.probes is not None:
        if args.probes <= 0:
            print("错误：--probes 必须 ≥ 1", file=sys.stderr)
            return EXIT_PROBE_FAIL
        probes = probes[:args.probes]

    # 1) 逐条嵌入探针（唯一可能联网的步骤；失败/降级诚实计数，绝不降级标定）。
    #    llm.embed 网络失败时静默退哈希（64 维）——对 dense 档标定而言与失败同责，
    #    按 EMBED_FALLBACK_DIM 维度识别并剔除，全部失败/降级即非零退出。
    probe_vecs: list[list[float]] = []
    probe_failed = probe_degraded = 0
    expected_dim: int | None = None
    for text in probes:
        try:
            vec = llm.embed(text)
        except Exception:
            probe_failed += 1
            continue
        if len(vec) == settings.EMBED_FALLBACK_DIM:
            probe_degraded += 1  # 哈希兜底维度：疑似网络不可用，不参与 dense 分布
            continue
        if expected_dim is None:
            expected_dim = len(vec)
        if len(vec) == expected_dim:
            probe_vecs.append(vec)
        else:
            probe_failed += 1  # 探针间维度不一致（同批嵌入不应发生）：诚实剔除
    if not probe_vecs:
        print("错误：全部探针嵌入失败或降级为哈希兜底"
              f"（失败 {probe_failed} / 降级 {probe_degraded}，共 {len(probes)} 条）"
              "——dense 档标定需要真实稠密嵌入（bge-m3 等），请检查嵌入后端与网络后重试",
              file=sys.stderr)
        return EXIT_PROBE_FAIL

    # 2) 只读打开库，读取可比嵌入行（维度过滤 + 计数说明）
    try:
        conn = open_readonly(args.db)
    except FileNotFoundError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return EXIT_NO_SAMPLES
    try:
        rows, stats = load_embeddings(conn, expected_dim)
    finally:
        conn.close()
    if not rows:
        print(f"错误：库内没有与探针同维（{expected_dim} 维）的可比嵌入行"
              f"（扫描 {stats['scanned']} 行，维度不符 {stats['dim_mismatch']}、"
              f"空 {stats['empty']}、解析失败 {stats['bad_json']}）——"
              "空库或嵌入模型不匹配，无法标定", file=sys.stderr)
        return EXIT_NO_SAMPLES

    # 3) 跨主题相似度分布 + 融合分参照分布 → 报告（只出数，不改任何阈值）
    sims = collect_similarities(probe_vecs, [v for _, _, v in rows])
    _print_report(sys.stdout, args.db, len(probes), len(probe_vecs),
                  probe_failed, probe_degraded, rows, stats, sims,
                  probe_builtin=len(PROBES))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
