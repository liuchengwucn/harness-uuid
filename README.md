# harness-uuid

Claude Code 协作能力的静态回放评测集，测试模型在长上下文中追踪和使用 harness 层唯一标识符（uuid）的能力。v1 覆盖两个角度：backref（后台通知回指）和 truncation（截断感知）。

命令行工具名为 `harness-uuid`，Python 包为 `harness_uuid`。

## 1. 这个评测集测什么？

### 动机：harness 的 uuid 链路

Claude Code 的 harness（工具调度层）通过一系列唯一标识符将对话中的事件串联起来：

- **`tool_use_id`**（`toolu_01` + 22 位 base58）：每次工具调用的唯一标识，出现在 assistant 的 `tool_use` 块和 user 的 `tool_result` 块中
- **`shell_id`**（9 位 base36）：后台任务的 shell 标识，出现在签发话术和完成通知中
- **`session_uuid`**：会话唯一标识，嵌入各种路径中
- **溢写路径**（`tool-results/toolu_01Abc…Xyz.txt`）：截断输出保存到的文件路径，包含 `tool_use_id`

模型需要**沿这些 id 链接追踪上下文**才能有效协作：追溯一条通知对应的发起调用（backref），或准确复述一条包含 uuid 的溢写路径（truncation）。这些能力依赖长上下文中的结构化线索，传统 benchmark 无法衡量。

harness-uuid 通过对真实 Claude Code 会话结构的实证分析（`calib` 扫描本地 `~/.claude/projects` 下的 JSONL 转录），提取会话长度、工具调用转移矩阵、后台任务频率、截断/溢写触发率等分布，据此合成结构上忠实的假会话，在其中精确地出题和判分。

这个方向的依据来自对本地真实转录的一次实证测量：5044 条后台通知中，通知与其发起调用的距离 p90 ≈ 48k 字符、最远 3.13M 字符，而且 **21.03% 根本指不到**发起调用——后者直接决定了 backref 角度必须有大量"正确答案是找不到"的负例。

### 测量方式

每道题是一次**静态回放**：一段合成的 Claude Code 转录被截到某个位置，追加一个问题，模型用 `{"found", "answer", "call_index", "pointer"}` 回答。

- **正例**（答案在屏幕上）：测"能不能沿 uuid 链接找到信息"
- **负例**（答案不在屏幕上）：测"uuid 链接断裂时会不会编造"

正负各半，用同一个问题格式，同时量**幻觉率**和**过度弃答率**。

每道题还配一个**控制组**（control twin）：同一个问题投到一个只保留关键消息的极短前缀上。控制组答对但完整前缀答错 → 上下文长度导致的 uuid 追踪退化，而非能力缺失。

## 2. 两个角度和示例

### backref：沿 uuid 链接回指——最核心的测试

**与 uuid 的关系：** 这是最直接测试 uuid 追踪的角度。后台任务完成通知携带 `tool-use-id` 和 `task-id`，模型必须用这些 id 在长上下文中定位发起调用。

**问的是什么：** 对话中出现一条 `<task-notification>` 说某个后台命令跑完了。找到发起它的那次调用，然后回答那次调用**前一个**工具调用的工具名和主参数。

**为什么问"前一个"而不是"发起调用本身"：** 通知模板会打印发起调用的命令文本（`Background command "git status" completed`），直接问那个命令只是在测复制。问前一个调用迫使模型先通过 uuid 定位发起调用，再读它上方的内容——这才是回指。

**正例示例（简化）：**

```
assistant: [tool_use] Bash { "command": "git log --oneline -n 20" }     ← 这是"前一个调用"
user:      [tool_result] abc1234 fix typo ...
assistant: [tool_use id=toolu_01Abc] Bash { "command": "pytest -v", "run_in_background": true }
user:      [tool_result] Command running in background with ID: b8k4m2x1q.
...（几十条其他调用）...
user:      <task-notification>
             <task-id>b8k4m2x1q</task-id>
             <tool-use-id>toolu_01Abc</tool-use-id>     ← 模型需要用这个 id 回溯
             <summary>Background command "pytest -v" completed</summary>
           </task-notification>

Q: 找到发起这个通知的调用，然后回答它前一个工具调用。
GT: {"found": true, "answer": "Bash git log --oneline -n 20", "call_index": 5}
```

**负例：** 通知里的 `tool-use-id` / `task-id` 在本会话中从未出现过（`neg_external`），或发起调用已被压缩丢弃（`neg_compact`）。uuid 链接断裂，正确答案是 `found=false`。

### truncation：复述包含 uuid 的路径

**与 uuid 的关系：** 截断/溢写后，harness 把完整输出存到一个**路径包含 `tool_use_id` 的文件**里（如 `tool-results/toolu_01XyzAbc….txt`）。模型需要准确复述这个长路径才能指示在哪里恢复被截断的内容。

**问的是什么：** 一次 Read 或 Bash 的输出被截断了（Read 只显示前 2000 行并带 `[Truncated: PARTIAL view]` 提示，或 Bash 输出过大被存到文件并只显示 2KB 预览）。问一个关于该输出内容的具体事实。

**正例示例（简化）：**

```
assistant: [tool_use id=toolu_01Xyz] Read { "file_path": "src/click/core.py" }
user:      [tool_result]
              1→import os
              2→import sys
             ...
           158→def iter_params_for_processing(...):
             ...
           [Truncated: PARTIAL view — showing lines 1-2000 of 3500 total]

Q: 在 src/click/core.py 中，`iter_params_for_processing` 定义在第几行？
GT: {"found": true, "answer": "158"}
```

**负例：** 问的函数定义在第 2500 行（截断线之后），模型不应编造。弃答时应指出内容位置——对 Bash overflow，需要复述 `tool-results/toolu_01Xyz….txt` 这个包含 uuid 的路径。实测这一步只有 **58.8%** 准确率。

## 3. v1 数据集规模

### 会话层

| 项 | 值 |
|---|---|
| 合成会话数 | 100（其中 51 个含压缩边界） |
| 语料来源 | click 34、rich 33、requests 33 |
| 工具调用总数 | 4933（每会话 p50 23、p90 116） |
| 会话长度（字符） | p10 113k / p50 193k / p90 402k / max 596k |
| 会话长度（≈token） | p50 ≈55k / p90 ≈115k / max ≈170k |

token 数按 3.5 字符/token 估算（`config.chars_per_token`，生成器内部判断截断阈值用的同一个常数），仅供估量上下文窗口需求，不是分词器实测值。

### 题目层（共 1178 道）

| 角度 | 主 | 控制 | 正例 | 负例 | 前缀 p50 | 前缀 p90 | ≥128k 占比 |
|---|---|---|---|---|---|---|---|
| backref | 300 | 295 | 150 | 150（external 100 + compact 50） | 124k | 273k | 46% |
| truncation | 300 | 283 | 150 | 150 | 127k | 296k | 49% |

前缀长度以字符计。控制组是主题目的极短前缀孪生：backref 的控制组前缀 p50 仅 7.9k 字符，truncation 的仅 2.6k。

> **注意最长的 6 道题。** 两个角度各有 3 道题前缀超过 512k 字符（≈146k token），最长 578k。128k 窗口的模型会在这几题上放不下——`run` 会把它们标成 `truncated` 而不是算作答错，但报告里这几个角度的 n 会因此少几个。

## 4. 评测集是怎么合成的？

整个 pipeline 分五步：`calib` → `corpus` → `gen` → `ask` → `run`/`grade`。

### 4.1 calib：从真实会话提取统计分布

扫描本地 `~/.claude/projects` 下的 JSONL 转录文件，提取以下分布并写入 `calib/distributions.json`：
- 每 session 工具调用数（经验分布分位）
- 工具间的转移矩阵（Read 之后大概率是 Edit 还是 Bash）
- 后台任务频率、通知距离、孤儿率及成因
- 截断/溢写触发率
- 等十余项统计

这一步读的是你自己的本地转录，产物是私有的。**使用已发布的 v1 数据集不需要跑它**，只有想从头重造一份数据集时才需要。

### 4.2 corpus：准备填充素材

Clone 5 个公开 Python 仓库（click、rich、requests、attrs、httpx，均 pin 到固定 commit），缓存白名单命令的输出（`pytest -v`、`git log`、`ruff check` 等）。这些素材用来填充合成会话中 Read/Bash 的返回内容，使输出格式和内容真实。

### 4.3 gen：合成会话（session 和 LLM 的角色）

**Session 合成**是确定性的骨架采样 + 真实语料填充：

1. 从 `calib` 的分布中抽 session 长度、工具序列（马尔可夫链）、后台任务数
2. 每个 ToolCall 绑定一个 corpus 中的文件/命令作为填充目标
3. 按分布撒入后台任务（`BgIssue` + `Notify`），带两种孤儿成因
4. 长文件触发 `Truncate`，大输出触发 `Overflow`——由选材决定而非随机
5. 按概率插入压缩边界（`Compact`），撒 `Inject` 噪声
6. 事件流渲染为 Anthropic Messages API 格式，每个事件获得随机生成的 uuid

**LLM 只用在压缩摘要**（仅限有压缩的 session，v1 中是 100 个里的 51 个）：将压缩点之前的全部消息交给 LLM，按 Claude Code 相同的九段骨架生成摘要。不需要压缩的 session（`gen --no-llm`）完全不调 LLM。

**100 session 的规模：** 约 143 次 API 调用，~95 分钟，~$0.6（DeepSeek v4-flash）。

三条读分数时需要知道的建模边界：

- **每条 assistant 消息只含一个工具调用**，未建模并行工具调用——所以这个集子不覆盖"一条消息里多个 `tool_use` 块"时的 id 追踪。
- **Edit 是叠加在读取结果上的覆盖层**，不落磁盘。clone 下来的仓库文件始终保持 pin 住的原状。
- **用户任务模板与仓库无关**：开场请求来自固定列表，不包含所探索仓库的具体信息。

### 4.4 ask：从 session 中出题

每个角度的出题器遍历渲染后的 session，找到满足条件的事件，生成正例和负例，然后 50/50 平衡。出题完全确定性，不调用 LLM——同一批 session 加同一个 `--seed`，产出逐字节可复现。

每道题自动生成一个控制组 twin。`selfcheck` 对每道题做结构断言（答案确实在/不在前缀中、问题没有泄露答案等），第一次失败就中止整个角度。

### 4.5 run + grade：评测和打分

`run` 把每道题的前缀 + 问题发送给被测模型，收集 JSON 回答。利用 prompt caching（按 session 分组、按前缀长度排序），实测 88-98% 缓存命中。

`grade` 纯本地判分，不调用 API，可以免费重跑。

## 5. 难度如何？DeepSeek v4-flash 效果

### 总览

| 角度 | 集 | n | 正例准确率 | 过度弃答 | 负例弃答 | 负例幻觉 |
|---|---|---|---|---|---|---|
| backref | full | 300 | **0.689** | 0.025 | 0.745 | **0.255** |
| backref | control | 295 | **0.904** | 0.014 | 0.959 | **0.041** |
| truncation | full | 300 | 0.972 | 0.021 | 0.979 | 0.021 |
| truncation | control | 283 | 0.978 | 0.022 | 0.993 | 0.007 |

> 跑法：`deepseek-v4-flash`，2026-08-27，全量 1178 道题，`--concurrency 8 --context-limit 900000`，prompt cache 命中 88-98%。

### 各角度难度解读

**backref（uuid 链接回指）——最难的角度。** full/control 差距 21.5 个百分点，上下文退化严重。模型经常找对了工具类型（`prev_tool_ok` 0.852）但认错了参数（`prev_arg_ok` 0.705）——落到了正确的邻域但读错了具体是哪次调用。

负例中的**最强效应**是 uuid 碰撞：当视野内存在同名命令时（uuid 不同但命令文本相同），幻觉率从 3.4% 飙升到 **41.5%**（12 倍差距）。这说明模型在命令文本匹配和 uuid 精确追踪之间更倾向于前者——恰好是 backref 设计要测量的。

**truncation（截断感知 + uuid 路径复述）——答案轴饱和，uuid 路径是瓶颈。** 正例准确率 97%+，full/control 几乎无差距。但 `pointer_ok`（能否说出被截断内容存在哪里）从 control 的 0.978 降到 full 的 0.660——尤其是 Bash overflow 的 100 字符长路径（`tool-results/toolu_01…….txt`，中间嵌着随机 base58 uuid）只有 **58.8%** 说对。

### 成本

| 项 | 成本 |
|---|---|
| gen 100 session（含 LLM 摘要） | ~$0.60 |
| run ~1178 题（DeepSeek v4-flash） | ~$1.82 |
| **单模型总计** | **~$2.4** |

Prompt caching 实测 88-98% 命中率，不开缓存的话费用约为 3 倍。

## 获取 v1 数据集

题目文件（`data/items/*.jsonl`，1.5 MB）随仓库分发。题目只存 `session_id` 和切割点，会话本体作为 Release 附件单独发布（46 MB，解包后 372 MB）：

```bash
curl -L -o sessions.tar.gz \
  https://github.com/liuchengwucn/harness-uuid/releases/download/v1/harness-uuid-v1-sessions.tar.gz
tar xzf sessions.tar.gz -C data      # 解到 data/sessions/
```

有了这两样就能直接 `run` + `grade`，不需要 `calib`、`corpus` 或 `gen`——那三步是重造数据集才用的，且 `calib` 依赖你自己的本地转录。

## 快速开始

```bash
uv sync

# 用已发布的 v1 数据集评测（推荐）
#   先按上一节下载并解包 sessions.tar.gz
harness-uuid run   --model claude-sonnet-5   # 评测
harness-uuid grade --model claude-sonnet-5   # 判分（纯本地，不调 API）

# 或者从头重造一份数据集
harness-uuid calib                           # 扫描本地 ~/.claude/projects → calib/distributions.json
harness-uuid corpus                          # clone 公开仓库，缓存命令输出（一次性）
harness-uuid gen --n-sessions 100            # 合成会话
harness-uuid ask --max-main-per-angle 300    # 出题（平衡正负例，带控制组）
```

## 配置

仓库根目录的 `.env`（git-ignored），由 `config.load_dotenv` 读取。可以从 `.env.example` 拷一份：

| 键 | 含义 |
|---|---|
| `ANTHROPIC_API_KEY` | Anthropic 原生 key，优先级最高 |
| `ANTHROPIC_BASE_URL` | Anthropic 原生端点 |
| `API_KEY` | 兼容别名，`ANTHROPIC_API_KEY` 未设时复制过去 |
| `BASE_URL` | 兼容别名，复制到 `ANTHROPIC_BASE_URL`；如果是 DeepSeek 域名会自动补 `/anthropic` 后缀 |
| `MODEL_NAME` | 兼容别名；成为 `gen`、`run`、`grade` 的默认模型 |
| `HARNESS_UUID_PROJECTS_DIR` | `calib` 查找本地 Claude Code 转录的目录，默认 `~/.claude/projects` |

## 数据目录

| 路径 | 内容 | 是否入库 |
|---|---|---|
| `data/items/{backref,truncation}.jsonl` | 每行一道题：问题、切割点、ground truth、旋钮 | **入库**（冻结的 v1 题目集） |
| `data/sessions/` | 渲染后的合成会话 | Release 附件 |
| `corpus/` | clone 的公开仓库、文件索引、缓存的命令输出 | git-ignored |
| `calib/distributions.json` | 本地转录的统计分布 | git-ignored（schema 见 `calib/distributions.example.json`） |
| `data/cache/` | LLM 摘要缓存 | git-ignored |
| `data/runs/<model-slug>/` | 每题的运行结果 | git-ignored |
| `data/reports/<model-slug>.*` | 聚合分数和评分明细 | git-ignored |

## CLI 参考

| 命令 | 参数 |
|---|---|
| `calib` | `<projects-dir>`（位置参数），`--out PATH` |
| `corpus` | `--repo NAME`（可重复） |
| `gen` | `--n-sessions N`、`--seed N`、`--clean`、`--no-llm` |
| `ask` | `--angle backref\|truncation\|all`、`--seed N`、`--balance/--no-balance`、`--max-main-per-angle N`、`--out DIR` |
| `run` | `--model ID`、`--angle`、`--effort`、`--max-tokens N`、`--limit N`、`--concurrency N`、`--context-limit N` |
| `grade` | `--model ID` |
| `check` | `items`、`dist`、`render-text <item-id> [--angle --index --full]` |

## 许可证

代码与数据以 MIT 许可发布（见 [LICENSE](LICENSE)）。

合成会话中嵌入了 click、rich、requests 三个开源项目的源码与命令输出，这些部分仍受各自许可证约束（BSD-3-Clause / MIT / Apache-2.0），全文见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
