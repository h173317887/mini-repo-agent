"""Smoke-test summarization with DeepSeek: uv run python check_summarization.py."""

import os

from dotenv import load_dotenv
from langchain.agents.middleware import wrap_model_call
from langchain_core.messages import AIMessage, HumanMessage
from langchain_deepseek import ChatDeepSeek

from mini_repo_agent.graph import create_deep_agent
from mini_repo_agent.middleware.summarization import (
    _DeepAgentsSummarizationMiddleware,
)


def main() -> None:
    load_dotenv()
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit("请在 .env 中配置 DEEPSEEK_API_KEY。")

    model = ChatDeepSeek(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
        api_key=api_key,
        api_base=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        extra_body={"thinking": {"type": "disabled"}},
    )
    release_code = "MANGO-4729"
    history = [
        HumanMessage(content=f"这次发版的代号是 {release_code}，请记住它。"),
        AIMessage(content=f"已记录发版代号 {release_code}。"),
        HumanMessage(content="本次发版需要在周五前准备好。"),
        AIMessage(content="已记录截止时间。"),
        HumanMessage(content="这次发版的代号是什么？只输出完整代号。"),
    ]
    model_messages = []

    @wrap_model_call
    def capture_messages(request, handler):
        model_messages.extend(request.messages)
        return handler(request)

    agent = create_deep_agent(
        model=model,
        middleware=[
            _DeepAgentsSummarizationMiddleware(
                model=model,
                trigger=("messages", len(history)),
                keep=("messages", 1),
            ),
            capture_messages,
        ],
    )
    result = agent.invoke({"messages": history})
    summary, latest = model_messages
    answer = result["messages"][-1]
    print(f"原始输入 {len(history)} 条，模型实际输入 {len(model_messages)} 条")
    print(f"摘要 {summary.content}")
    print(f"回答 {answer.content}")

    assert summary.additional_kwargs.get("lc_source") == "summarization"
    assert latest == history[-1]
    assert result["messages"][: len(history)] == history
    assert release_code in str(summary.content), "摘要遗漏了发版代号"
    assert release_code in str(answer.content), "最终回答遗漏了发版代号"
    print("真实模型摘要检查通过")


if __name__ == "__main__":
    main()
