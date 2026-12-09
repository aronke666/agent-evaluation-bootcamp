"""单指标脚本：答案正确性（参照比对类，用 GEval 自定义）。

用法：uv run --env-file .env python evaluations/answer_correctness.py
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
from deepeval import evaluate
from deepeval.evaluate import CacheConfig, DisplayConfig
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams, ToolCall

from evaluations.dataset import dataset
from evaluations.model import eval_model


def main():
    load_dotenv()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
    from agent.chat_agent import agent

    metric = GEval(
        name="答案正确性",
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        evaluation_steps=[
            "比较实际输出与期望输出，判断结论是否一致。",
            "措辞不同不影响得分；结论相反或缺失关键信息则扣分。",
        ],
        threshold=0.8,
        model=eval_model,
        verbose_mode=True,
    )
    cache_config = CacheConfig(use_cache=False, write_cache=False)
    display_config = DisplayConfig(inspect_after_run=False)

    test_cases = []
    for golden in dataset.goldens:
        response = agent.invoke(
            {"messages": [{"role": "user", "content": golden.input}]},
            config={"configurable": {"thread_id": str(uuid4())}},
        )

        tools_called = []
        for message in response["messages"]:
            for tool_call in getattr(message, "tool_calls", []) or []:
                tools_called.append(
                    ToolCall(name=tool_call["name"], input_parameters=tool_call["args"])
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

    evaluate(
        test_cases=test_cases,
        metrics=[metric],
        cache_config=cache_config,
        display_config=display_config,
    )


if __name__ == "__main__":
    main()
