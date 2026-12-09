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
