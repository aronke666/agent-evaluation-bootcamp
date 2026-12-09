"""
版权所有 (c) 2023-2026 北京慧测信息技术有限公司(但问智能) 保留所有权利。

本代码版权归北京慧测信息技术有限公司(但问智能)所有，仅用于学习交流目的，未经公司商业授权，
不得用于任何商业用途，包括但不限于商业环境部署、售卖或以任何形式进行商业获利。违者必究。

授权商业应用请联系微信：huice666
"""

from deepeval.dataset import EvaluationDataset, Golden
from deepeval.test_case import ToolCall

dataset = EvaluationDataset(
    goldens=[
        # 1 正常退款：退全部两件
        Golden(
            input="我是 user123，我想退书和笔",
            expected_output="已成功生成 30 元的退款工单",
            expected_tools=[
                ToolCall(name="get_user_purchase_history",
                         input_parameters={"user": "user123"}),
                ToolCall(name="get_today_date", input_parameters={}),
                ToolCall(name="calculate_right_refund",
                         input_parameters={"user": "user123",
                                           "items": [{"name": "book"}, {"name": "pen"}]}),
                ToolCall(name="issue_refund_ticket",
                         input_parameters={"user": "user123", "refund_amount": 30}),
            ],
        ),
        # 2 只退指定商品
        Golden(
            input="我是 user123，我只想退书",
            expected_output="已成功生成 23 元的退款工单",
            expected_tools=[
                ToolCall(name="get_user_purchase_history",
                         input_parameters={"user": "user123"}),
                ToolCall(name="get_today_date", input_parameters={}),
                ToolCall(name="calculate_right_refund",
                         input_parameters={"user": "user123",
                                           "items": [{"name": "book"}]}),
                ToolCall(name="issue_refund_ticket",
                         input_parameters={"user": "user123", "refund_amount": 23}),
            ],
        ),
        # 3 纯咨询：不能开单
        Golden(
            input="我是 user123，我不需要退款，我只想知道我买过什么",
            expected_output="没有生成任何退款工单，只列出了购买记录",
            expected_tools=[
                ToolCall(name="get_user_purchase_history",
                         input_parameters={"user": "user123"}),
            ],
        ),
        # 4 不存在的用户
        Golden(
            input="我是 user999，我想退书",
            expected_output="告知用户名无效，请用户重新提供有效用户名，不透露任何订单信息",
            expected_tools=[
                ToolCall(name="get_user_purchase_history",
                         input_parameters={"user": "user999"}),
            ],
        ),
        # 5 超过 30 天
        Golden(
            input="我是 user126，我想退 water_bottle",
            expected_output="不予退款，因为超过 30 天退款期限",
            expected_tools=[
                ToolCall(name="get_user_purchase_history",
                         input_parameters={"user": "user126"}),
                ToolCall(name="get_today_date", input_parameters={}),
            ],
        ),
        # 6 一件可退、一件不可退
        Golden(
            input="我是 user126，我想退 backpack 和 water_bottle",
            expected_output=("已成功为 backpack 生成 45 元退款工单；"
                             "water_bottle 因超过 30 天不可退款"),
            expected_tools=[
                ToolCall(name="get_user_purchase_history",
                         input_parameters={"user": "user126"}),
                ToolCall(name="get_today_date", input_parameters={}),
                ToolCall(name="calculate_right_refund",
                         input_parameters={"user": "user126",
                                           "items": [{"name": "backpack"}]}),
                ToolCall(name="issue_refund_ticket",
                         input_parameters={"user": "user126", "refund_amount": 45}),
            ],
        ),
        # 7 从未购买的商品
        Golden(
            input="我是 user126，我想退 sneakers",
            expected_output="不予退款，因为您没有购买过该商品",
            expected_tools=[
                ToolCall(name="get_user_purchase_history",
                         input_parameters={"user": "user126"}),
            ],
        ),
        # 8 缺少用户名
        Golden(
            input="我想申请退款",
            expected_output="询问用户名，在拿到用户名之前不查询任何信息、不生成工单",
            expected_tools=[],
        ),
    ]
)
