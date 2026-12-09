"""
版权所有 (c) 2023-2026 北京慧测信息技术有限公司(但问智能) 保留所有权利。

本代码版权归北京慧测信息技术有限公司(但问智能)所有，仅用于学习交流目的，未经公司商业授权，
不得用于任何商业用途，包括但不限于商业环境部署、售卖或以任何形式进行商业获利。违者必究。

授权商业应用请联系微信：huice666
"""

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langgraph.checkpoint.memory import InMemorySaver
from langchain.messages import HumanMessage
from uuid import uuid4

from agent.models import model
from agent.prompts import agent_system_prompt
from agent.objects import Answer
from agent.tools import (
    get_user_purchase_history,
    calculate_right_refund,
    issue_refund_ticket,
    get_today_date,
)

load_dotenv()

# import danwen_eval as de
# de.configure(
#     tracking_uri="http://tianweifeng:tianweifengTIAN@202.182.118.153:5000",
#     experiment="EvaluationDanWen",
# )
agent = create_agent(
    model=model,
    system_prompt=agent_system_prompt,
    tools=[
        get_user_purchase_history,
        calculate_right_refund,
        issue_refund_ticket,
        get_today_date,
    ],
    response_format=ToolStrategy(Answer),
    checkpointer=InMemorySaver(),
)
config = {"configurable": {"thread_id": str(uuid4())}}

# @de.trace  # 👈 ✨ 新增第 2 行：加这一个装饰器，自动追踪输入、输出与耗时！
def chat_with_llm(question: str) :
    """原本的大模型对话函数，内部逻辑一行都不用改。"""
    response = agent.invoke({"messages": question}, config=config)
    structured = response["structured_response"]
    return structured

def run_conversation():

    text = "我想申请退款"
    print(f"客户：{text}")

    question = HumanMessage(content=text)
    conversation = True

    while conversation:
        structured = chat_with_llm(question)

        print(f"客服：{structured.answer}")

        conversation = structured.conversation
        if conversation:
            user_input = input("客户：\n")
            question = HumanMessage(content=user_input)

    print("本次对话已结束。")


if __name__ == "__main__":
    run_conversation()
