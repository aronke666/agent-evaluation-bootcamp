"""
版权所有 (c) 2023-2026 北京慧测信息技术有限公司(但问智能) 保留所有权利。

本代码版权归北京慧测信息技术有限公司(但问智能)所有，仅用于学习交流目的，未经公司商业授权，
不得用于任何商业用途，包括但不限于商业环境部署、售卖或以任何形式进行商业获利。违者必究。

授权商业应用请联系微信：huice666
"""

from langchain.tools import tool
import logging
from datetime import date

from agent.data import users_data
from agent.objects import PurchaseItem

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


@tool
def get_user_purchase_history(user: str) -> dict:
    """根据用户名返回该用户的购买记录字典；如果用户不存在，返回说明信息。"""
    logging.info(f"调用 get_user_purchase_history，用户：{user}")
    if users_data.get(user):
        return users_data[user]
    return {"status": "未找到该用户名"}


@tool
def calculate_right_refund(user: str, items: list[PurchaseItem]) -> str:
    """根据用户名和要退的商品列表，返回应退金额。"""
    logging.info(f"调用 calculate_right_refund，用户：{user}")

    if not users_data.get(user):
        return "未找到该用户名"

    total_refund = 0
    for item in items:
        record = users_data[user].get(item.name)
        if record:
            total_refund += record["price"]

    return f"应退金额为：{total_refund}"


@tool
def issue_refund_ticket(user: str, refund_amount: int) -> str:
    """为指定用户生成指定金额的退款工单，交由人工团队复核执行。"""
    logging.info(f"调用 issue_refund_ticket，用户：{user}，金额：{refund_amount}")
    return f"退款工单已成功生成，金额 {refund_amount}"


@tool
def get_today_date() -> str:
    """返回今天的日期，格式 YYYY-MM-DD。此工具不需要任何参数。
    只有在已确认用户存在、且确实有商品要退时才使用。"""
    logging.info("调用 get_today_date")
    return date.today().isoformat()
