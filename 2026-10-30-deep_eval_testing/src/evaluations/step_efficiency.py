"""单指标脚本：步骤效率（执行轨迹类）。

用法：uv run --env-file .env python evaluations/step_efficiency.py

与 answer_correctness.py 的区别：
- answer_correctness 评估「最终答案对不对」，手动跑 agent、拼 LLMTestCase、
  最后一次性 evaluate()；
- 本脚本评估「Agent 的执行过程是否高效」，使用 deepeval 的追踪（tracing）模式：
  evals_iterator 逐条吐出 golden → 带 CallbackHandler 运行 agent →
  CallbackHandler 把每一步（LLM 调用、工具调用）记录成 trace →
  循环体结束时 deepeval 自动用 metric 评估这条 trace，无需显式 evaluate()。

整体流程：

    evals_iterator 逐条吐出 golden
            ↓
    带着 CallbackHandler 运行 agent
            ↓
    CallbackHandler 把 agent 的每一步（LLM 调用、工具调用）记录成 deepeval trace
            ↓
    循环体结束 → deepeval 自动用 StepEfficiencyMetric 评估这条 trace
"""
"""
版权所有 (c) 2023-2026 北京慧测信息技术有限公司(但问智能) 保留所有权利。

本代码版权归北京慧测信息技术有限公司(但问智能)所有，仅用于学习交流目的，未经公司商业授权，
不得用于任何商业用途，包括但不限于商业环境部署、售卖或以任何形式进行商业获利。违者必究。

授权商业应用请联系微信：huice666
"""

import sys
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from deepeval.evaluate import CacheConfig, DisplayConfig
from deepeval.metrics import StepEfficiencyMetric
from deepeval.integrations.langchain import CallbackHandler

from evaluations.dataset import dataset
from evaluations.model import eval_model


def main():
    load_dotenv()
    # 把 src/agent 加进 sys.path 后导入被测 agent。
    # 放在 main() 里延迟导入，是为了让 load_dotenv() 先执行
    #（agent 初始化时要读 API key）。
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
    from agent.chat_agent import agent

    # StepEfficiencyMetric：执行轨迹类指标。
    # 它不看最终答案，而是用评判模型（model.py 里包装好的 LangChainJudgeModel）
    # 分析 agent 的整条调用轨迹——有没有多余的工具调用、绕路的步骤、
    # 重复的 LLM 调用等，给出 0~1 分：
    # - threshold=0.8：0.8 分以上算通过
    # - include_reason=True：让评委顺带输出扣分理由
    metric = StepEfficiencyMetric(
        threshold=0.8,
        model=eval_model,
        include_reason=True,
    )
    # 完全禁用缓存：保证每次重跑都是真实调用、真实打分
    #（调试期正确选择，跑通了可以开 cache 省钱）
    cache_config = CacheConfig(use_cache=False, write_cache=False)
    # 跑完后不进入交互式查看界面，适合脚本/CI 场景
    display_config = DisplayConfig(inspect_after_run=False)

    # evals_iterator 是 deepeval 的迭代器协议：
    # - 逐条 yield 出 dataset.py 里定义的 8 条 golden（退款场景测试集）
    # - 每次循环体结束时，自动把本次收集到的 trace 与当前 golden 关联，
    #   并用 metric 打分（评估发生在迭代器的隐式钩子里）
    for golden in dataset.evals_iterator(
        metrics=[metric],
        cache_config=cache_config,
        display_config=display_config,
    ):
        agent.invoke(
            {"messages": [{"role": "user", "content": golden.input}]},
            config={
                # 每条 golden 用全新的会话线程，
                # 防止 8 个用例之间的对话历史互相污染
                "configurable": {"thread_id": str(uuid4())},
                # 关键：挂上 deepeval 的 LangChain 回调，
                # 把这次 invoke 期间 agent 的所有动作（每次 LLM 调用、
                # 每次工具调用及参数）自动记录成一条 deepeval trace
                "callbacks": [CallbackHandler()],
            },
        )


if __name__ == "__main__":
    main()
