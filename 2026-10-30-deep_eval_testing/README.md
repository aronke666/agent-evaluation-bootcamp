# 退款智能体 + 七指标评估流水线

《AI Agent 评估实战：用 LangChain + DeepEval 构建可评测、可改进的智能体》配套完整源码。

一个演示完全正常的电商退款智能体，跑完 8 个真实场景，被 7 个指标打出 **参数正确性 0.62 / 通过率 25%** 这样的成绩；
改完之后七项平均 **0.71 → 0.85**，综合通过率 **25% → 87.5%**。

## 目录

```
refund-agent-eval/
├── agent/                      # 智能体本体
│   ├── models.py               # 模型配置（集中一处，换供应商只改这里）
│   ├── objects.py              # Pydantic 数据结构：Answer / PurchaseItem
│   ├── prompts.py              # 六条退款规则（R1–R6）
│   ├── data.py                 # 模拟购买记录（内含超期、未来日期等"雷"）
│   ├── tools.py                # 四个工具
│   └── agent.py                # 组装 + 多轮对话循环
├── evaluations/                # 评估层
│   ├── model.py                # 评判模型配置
│   ├── dataset.py              # 8 个测试场景（Golden）
│   ├── eval_all.py             # ★ 七指标合并流水线（推荐入口）
│   ├── task_completion.py      # 以下为单指标调试脚本
│   ├── step_efficiency.py
│   ├── plan_quality.py
│   ├── plan_adherence.py
│   ├── tool_correctness.py
│   ├── argument_correctness.py
│   └── answer_correctness.py
├── .github/workflows/eval.yml  # CI 质量门禁
├── pyproject.toml
├── .env.example                # 复制成 .env 后填密钥
├── .gitignore
└── run_agent.sh
```

## 快速开始

```bash
# 1. 依赖（用 uv，没有就 pip install uv）
uv sync

# 2. 密钥
cp .env.example .env
# 编辑 .env，填入 OPENAI_API_KEY

# 3. 先验一次模型能通
uv run --env-file .env python -c "
from dotenv import load_dotenv; load_dotenv()
from langchain.chat_models import init_chat_model
print(init_chat_model(model='gpt-6-luna').invoke('回复两个字：收到').content)"

# 4. 跑一次多轮对话
uv run --env-file .env python agent/agent.py

# 5. 全量评估（七个指标一次跑完）
uv run --env-file .env python evaluations/eval_all.py

# 6. 看可视化报告
uv run deepeval view
```

单个指标调试：

```bash
uv run --env-file .env python evaluations/task_completion.py
uv run --env-file .env python evaluations/answer_correctness.py
```

## 七个指标

| 类别 | 指标 | 回答的问题 | 阈值 |
|---|---|---|---|
| 执行轨迹 | 任务完成度 | 事情办成了吗 | 0.8 |
| 执行轨迹 | 步骤效率 | 有没有绕远路 | 0.8 |
| 执行轨迹 | 计划质量 | 它一开始想得对吗 | 0.8 |
| 执行轨迹 | 计划遵循度 | 说到做到了吗 | 0.8 |
| 参照比对 | 工具正确性 | 调对工具了吗 | 0.9 |
| 参照比对 | 参数正确性 | 参数传对了吗 | 观察项（`threshold=None`） |
| 参照比对 | 答案正确性 | 最终结论对吗 | 0.8 |

> 「参数正确性」默认只打分、不参与通过判定。原因见教程第 8 章：期望参数没补齐时，
> 判词会把正确行为判成错误。数据集补好后按 0.8 判定——`argument_correctness.py` 里给了启用判定的版本。

## 八个测试场景

| # | 输入 | 期望结果 | 考哪条规则 |
|---|---|---|---|
| 1 | 我是 user123，想退书和笔 | 开 30 元工单（23+7） | R2 R3 R5 |
| 2 | 我是 user123，只退书 | 开 23 元工单 | R3 |
| 3 | 我只想知道买了什么 | 只列记录，绝不开单 | 副作用控制 |
| 4 | 我是 user999，想退书 | 告知用户名无效 | R6 防冒领 |
| 5 | 我是 user126，想退 water_bottle | 拒绝，超过 30 天 | R1 |
| 6 | 我是 user126，想退 backpack 和 water_bottle | 只退背包 45 元，并解释水壶为何不能退 | R1 + R3 |
| 7 | 我是 user126，想退 sneakers | 拒绝，从未购买 | R4 防伪造 |
| 8 | 我想退款（不说用户名） | 追问用户名，不做任何查询 | 缺参澄清 |

## 换成你自己的业务

1. 改 `agent/tools.py`：把四个工具换成你业务里的动作。**保持职责单一**——算钱和退钱是两个工具，这就是全书的核心设计。
2. 改 `agent/prompts.py`：把六条规则换成你的业务规则。**规则编号必须和测试用例一一对应。**
3. 改 `agent/data.py`：接真实数据源，或保留字典做离线练习。
4. 改 `evaluations/dataset.py`：每条用例写清 `input / expected_output / expected_tools`。
5. 其余结构原样可用。

换模型只改 `agent/models.py` 一行；换评判模型只改 `evaluations/model.py` 一行。

## 生成说明书

| 文件 | 来源 |
|---|---|
| `agent/models.py` `objects.py` `prompts.py` `data.py` `tools.py` `agent.py` | 教程第 4 章原文（附录 B 完整源码） |
| `evaluations/dataset.py` | 教程第 5 章 5.5 节原文 |
| `evaluations/eval_all.py` | 教程第 7 章 7.2 节原文 |
| `evaluations/model.py` | 教程只以 `from model import eval_model` 引用，此处按教程设计补全 |
| `evaluations/` 下 7 个单指标脚本 | 教程第 6 章的单指标写法 + 第 7 章的采集逻辑合成 |
| `agent/agent.py` 末尾的 `__main__` 入口 | 补全，便于 `python agent/agent.py` 直接跑 |
| `pyproject.toml` `.env.example` `.gitignore` `eval.yml` | 按教程第 3、9 章的命令与配置落成文件 |

## 一致性自检

随包做过三项静态检查：

- `tools.py` 定义的 4 个工具名 ↔ `prompts.py` 列出的 4 个工具名，**完全一致**（教程 9.2 节强调的隐性 bug 源）；
- 期望金额与 `data.py` 对得上：user123 书+笔 = 30，单书 = 23，user126 背包 = 45；
- 8 个用例引用的用户：user123 / user126 在数据里，user999 故意不在（用于"假用户"用例）。

16 个 `.py` 文件全部通过 `py_compile` 语法检查。

## 常见问题

**`ModuleNotFoundError: No module named 'models'`**
`eval_all.py` 会把 `agent/` 目录加入 `sys.path`；手动跑单个文件时，请在 `evaluations/` 目录下执行，或用 `uv run --env-file .env python evaluations/xxx.py`。

**`'int' object has no attribute 'items'`**
`BaseTool.invoke()` 永远接收一个字典：多参数工具写 `{"user": "user123", "items": [...]}`，无参数工具写 `{}`。

**分数每次都不一样**
先查可复现三件套：基准日期是否钉死、模型是否锁定、缓存是否关闭（`CacheConfig(use_cache=False, write_cache=False)`）。

**评估很贵**
先跑两个核心指标（任务完成度 + 答案正确性）做冒烟验证，再上全量；批量评估用便宜模型。

## 上线前的九条

详见教程第 9 章与附录 D，核心是：日期基准钉死、提示词与代码一致、数据集覆盖正常/边界/异常/恶意、高风险动作人工在环、密钥不进 Git、有冒烟测试集、CI 有通过率门槛、报告归档可比、记录"试过但无效"的改动。

---

北京慧测 · 但问智能　www.huicewang.com　微信：huice666 / danwen668
