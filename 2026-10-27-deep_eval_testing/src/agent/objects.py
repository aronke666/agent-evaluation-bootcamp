from pydantic import BaseModel, Field


class Answer(BaseModel):
    answer: str = Field(description="给用户看的回复内容")
    conversation: bool = Field(
        description=(
            "会话是否还需要继续。如果已经对退款做出最终决定，返回 False；"
            "如果还需要用户补充信息，返回 True"
        ),
        default=True,
    )


class PurchaseItem(BaseModel):
    name: str = Field(description="用户购买的商品名称")
