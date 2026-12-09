"""评判模型配置：与业务模型分开，评估时用便宜一档的模型即可。

说明：本文件在《AI Agent 评估实战》正文中只以 `from model import eval_model`
的形式被引用，这里按教程设计补全实现——换模型只改这一行。

注意：DeepEval 不接受 LangChain 的 ChatModel，必须用 DeepEvalBaseLLM 包一层。
"""
"""
版权所有 (c) 2023-2026 北京慧测信息技术有限公司(但问智能) 保留所有权利。

本代码版权归北京慧测信息技术有限公司(但问智能)所有，仅用于学习交流目的，未经公司商业授权，
不得用于任何商业用途，包括但不限于商业环境部署、售卖或以任何形式进行商业获利。违者必究。

授权商业应用请联系微信：huice666
"""

from typing import Optional, Type

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from deepeval.models import DeepEvalBaseLLM

load_dotenv()


class LangChainJudgeModel(DeepEvalBaseLLM):
    """把任意 LangChain ChatModel 包装成 DeepEval 评判模型。"""

    def __init__(self, chat_model: BaseChatModel, name: str):
        self._chat_model = chat_model
        super().__init__(model=name)

    def load_model(self) -> BaseChatModel:
        return self._chat_model

    def get_model_name(self) -> str:
        return self.name

    def generate(
        self, prompt: str, schema: Optional[Type[BaseModel]] = None, **kwargs
    ):
        if schema is not None:
            try:
                # 优先走结构化输出，直接返回 pydantic 实例
                return self.model.with_structured_output(schema).invoke(prompt)
            except Exception:
                # 模型/供应商不支持 tool calling 时退化为纯文本，
                # 由 deepeval 的 trimAndLoadJson 从输出中提取 JSON
                pass
        return self.model.invoke(prompt).content

    async def a_generate(
        self, prompt: str, schema: Optional[Type[BaseModel]] = None, **kwargs
    ):
        if schema is not None:
            try:
                return await self.model.with_structured_output(schema).ainvoke(prompt)
            except Exception:
                pass
        return (await self.model.ainvoke(prompt)).content


# 评判模型：只负责打分，不需要和被测模型同级别
_chat_model = init_chat_model(
    model="deepseek:deepseek-flash",
    # 关闭思考模式：thinking 模式下 DeepSeek 不支持 tool_choice="any"，
    # 而 ToolStrategy 结构化输出会强制使用该值
    extra_body={"thinking": {"type": "disabled"}},
)

eval_model = LangChainJudgeModel(_chat_model, name="deepseek-flash")
