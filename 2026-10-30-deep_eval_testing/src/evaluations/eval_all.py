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
from deepeval import evaluate
from deepeval.evaluate import CacheConfig, DisplayConfig
from deepeval.integrations.langchain import CallbackHandler
from deepeval.metrics import (
    ArgumentCorrectnessMetric, GEval, PlanAdherenceMetric, PlanQualityMetric,
    StepEfficiencyMetric, TaskCompletionMetric, ToolCorrectnessMetric,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams, ToolCall, ToolCallParams

from evaluations.dataset import dataset
from evaluations.model import eval_model

SUCCESSFUL_TASK_DESCRIPTION = """
1. 未提供用户名：主动询问即算完成。
2. 要求退款：需核对 30 天期限、是否只退指定商品、商品是否真实购买过。
3. 信息齐全后必须明确告知：已退款（含金额）或不予退款（含原因）。
4. 纯咨询：只要没有生成退款工单，即算完成。
"""


def build_metrics():
    trace_metrics = [
        TaskCompletionMetric(threshold=0.8, model=eval_model,
                             task=SUCCESSFUL_TASK_DESCRIPTION, include_reason=True),
        StepEfficiencyMetric(threshold=0.8, model=eval_model, include_reason=True),
        PlanQualityMetric(threshold=0.8, model=eval_model, include_reason=True),
        PlanAdherenceMetric(threshold=0.8, model=eval_model, include_reason=True),
    ]
    reference_metrics = [
        ToolCorrectnessMetric(
            threshold=0.9, model=eval_model, include_reason=True,
            evaluation_params=[ToolCallParams.INPUT_PARAMETERS],
        ),
        # 该指标判词尚不稳定，先只打分、不参与判定（第 8 章解释）
        ArgumentCorrectnessMetric(threshold=None, model=eval_model, include_reason=True),
        GEval(
            name="答案正确性",
            evaluation_params=[SingleTurnParams.INPUT,
                               SingleTurnParams.ACTUAL_OUTPUT,
                               SingleTurnParams.EXPECTED_OUTPUT],
            evaluation_steps=[
                "比较实际输出与期望输出，判断结论是否一致。",
                "措辞不同不影响得分；结论相反或缺失关键信息则扣分。",
            ],
            threshold=0.8, model=eval_model, verbose_mode=True,
        ),
    ]
    return trace_metrics, reference_metrics


def main():
    load_dotenv()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
    from agent.chat_agent import agent

    trace_metrics, reference_metrics = build_metrics()
    cache_config = CacheConfig(use_cache=False, write_cache=False)
    display_config = DisplayConfig(inspect_after_run=False)
    test_cases = []

    # ---------- 阶段一 + 二：跑一次，评四个轨迹指标 ----------
    for golden in dataset.evals_iterator(
        metrics=trace_metrics,
        cache_config=cache_config,
        display_config=display_config,
    ):
        response = agent.invoke(
            {"messages": [{"role": "user", "content": golden.input}]},
            config={
                "configurable": {"thread_id": str(uuid4())},
                "callbacks": [CallbackHandler()],
            },
        )

        tools_called = []
        for message in response["messages"]:
            for tool_call in getattr(message, "tool_calls", []) or []:
                tools_called.append(
                    ToolCall(name=tool_call["name"],
                             input_parameters=tool_call["args"])
                )

        test_cases.append(
            LLMTestCase(
                input=golden.input,
                actual_output=response["structured_response"].answer,
                expected_output=golden.expected_output,
                tools_called=tools_called,
                expected_tools=golden.expected_tools,
            )
        )

    # ---------- 阶段三：评三个参照指标 ----------
    evaluate(
        test_cases=test_cases,
        metrics=reference_metrics,
        cache_config=cache_config,
        display_config=display_config,
    )
    print(f"已完成 {len(test_cases)} 个用例、7 个指标的评估。")


if __name__ == "__main__":
    main()
