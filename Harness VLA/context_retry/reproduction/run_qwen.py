"""Run RPent's API planner with a local multimodal Qwen chat-completions server."""

from pathlib import Path
import sys
from urllib.parse import urlsplit

import httpx
from pydantic_ai import Agent, ModelRetry
from pydantic_ai.capabilities import ProcessHistory
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from compact_history import compact_history
from run_one import notify_inference_done

REPO = Path(__file__).resolve().parent.parent / "RPent"
sys.path.insert(0, str(REPO))
from rpent.cli import main as cli
from rpent.planner import api_loop
from rpent.utils import http_rpc
from eval_files import install_episode_file_tools


class ModelRpcClient(http_rpc.HttpRpcClient):
    def call(self, method, args=(), kwargs=None, *, timeout_s=None):
        if method in {"predict", "segment"}:
            # The first genuine model request includes the checkpoint load.
            timeout_s = max(timeout_s or 0, 180)
        return super().call(method, args, kwargs, timeout_s=timeout_s)


class LocalQwenLoop(api_loop.ApiAgentLoop):
    def solve(self, **kwargs):
        result = super().solve(**kwargs)
        notify_inference_done()
        return result

    def _build_agent(self, system_prompt, toolkit):
        install_episode_file_tools(toolkit)
        tools = api_loop._build_tools(toolkit, no_images=False)
        for tool in tools:
            tool.sequential = True
        agent = Agent(
            self._model,
            system_prompt=system_prompt,
            tools=tools,
            model_settings={
                "max_tokens": self._max_tokens,
                "parallel_tool_calls": False,
                "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
            },
            capabilities=[ProcessHistory(processor=compact_history)],
            retries={"output": 4},
        )

        @agent.output_validator
        def require_finish(text: str) -> str:
            raise ModelRetry("Continue with a tool call. When done, use the finish tool.")

        return agent


def build_local_planner(planner_type, *, base_url, model, max_tokens, planner_timeout_s,
                        dashboard_events, no_images, **kwargs):
    address = urlsplit(base_url or "")
    if (planner_type != "api" or not model or no_images or address.scheme != "http"
            or address.hostname not in {"127.0.0.1", "::1", "localhost"}
            or address.path.rstrip("/") != "/v1" or address.username or address.password
            or address.query or address.fragment):
        raise ValueError("Use --planner api --model MODEL --base-url http://127.0.0.1:PORT/v1 with images.")
    # Use a placeholder key and bypass all environment-configured API proxies.
    provider = OpenAIProvider(base_url=base_url, api_key="local", http_client=httpx.AsyncClient(trust_env=False))
    return LocalQwenLoop(
        model=OpenAIChatModel(model, provider=provider),
        max_tokens=max_tokens,
        timeout_s=planner_timeout_s or 1200,
        dashboard_events=dashboard_events,
    )


if __name__ == "__main__":
    http_rpc.HttpRpcClient = ModelRpcClient
    cli.build_planner = build_local_planner
    raise SystemExit(cli.main())
