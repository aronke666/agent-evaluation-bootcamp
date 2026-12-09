"""单指标脚本：任务完成度（执行轨迹类）。

用法：uv run --env-file .env python evaluations/task_completion.py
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
from deepeval.metrics import TaskCompletionMetric
from deepeval.integrations.langchain import CallbackHandler

from evaluations.dataset import dataset
from evaluations.model import eval_model

SUCCESSFUL_TASK_DESCRIPTION = """
1. 未提供用户名：主动询问即算完成。
2. 要求退款：需核对 30 天期限、是否只退指定商品、商品是否真实购买过。
3. 信息齐全后必须明确告知：已退款（含金额）或不予退款（含原因）。
4. 纯咨询：只要没有生成退款工单，即算完成。
"""


def main():
    load_dotenv()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
    from agent.chat_agent import agent

    metric = TaskCompletionMetric(
        threshold=0.8,
        model=eval_model,
        task=SUCCESSFUL_TASK_DESCRIPTION,
        include_reason=True,
    )
    cache_config = CacheConfig(use_cache=False, write_cache=False)
    display_config = DisplayConfig(inspect_after_run=False)

    for golden in dataset.evals_iterator(
        metrics=[metric],
        cache_config=cache_config,
        display_config=display_config,
    ):
        agent.invoke(
            {"messages": [{"role": "user", "content": golden.input}]},
            config={
                "configurable": {"thread_id": str(uuid4())},
                "callbacks": [CallbackHandler()],
            },
        )


if __name__ == "__main__":
    main()
