#!/usr/bin/env bash
# 交互式跑一次多轮对话
set -e
uv run --env-file .env python agent/agent.py
