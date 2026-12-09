"""
版权所有 (c) 2023-2026 北京慧测信息技术有限公司(但问智能) 保留所有权利。

本代码版权归北京慧测信息技术有限公司(但问智能)所有，仅用于学习交流目的，未经公司商业授权，
不得用于任何商业用途，包括但不限于商业环境部署、售卖或以任何形式进行商业获利。违者必究。

授权商业应用请联系微信：huice666
"""

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
load_dotenv()

model = init_chat_model(
    model="deepseek:deepseek-flash",
    # 关闭思考模式：thinking 模式下 DeepSeek 不支持 tool_choice="any"，
    # 而 ToolStrategy 结构化输出会强制使用该值
    extra_body={"thinking": {"type": "disabled"}},
)

# response = model.invoke("用两句话介绍太阳")
# print(response.content)
