"""AWS Bedrock client for RLM."""

import asyncio
import os
from collections import defaultdict
from typing import Any

import boto3
from dotenv import load_dotenv

from rlm.clients.base_lm import BaseLM
from rlm.core.types import ModelUsageSummary, UsageSummary

load_dotenv()

DEFAULT_BEDROCK_REGION = os.getenv("AWS_DEFAULT_REGION", "us-east-1")


class BedrockClient(BaseLM):
    """
    LM Client for running models via AWS Bedrock's Converse API.
    """

    def __init__(
        self,
        model_name: str | None = None,
        region: str | None = None,
        **kwargs,
    ):
        super().__init__(model_name=model_name, **kwargs)

        region = region or DEFAULT_BEDROCK_REGION
        self.client = boto3.client("bedrock-runtime", region_name=region)
        self.model_name = model_name

        # Per-model usage tracking
        self.model_call_counts: dict[str, int] = defaultdict(int)
        self.model_input_tokens: dict[str, int] = defaultdict(int)
        self.model_output_tokens: dict[str, int] = defaultdict(int)
        self.model_total_tokens: dict[str, int] = defaultdict(int)

        # Last call tracking
        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0

    def completion(self, prompt: str | list[dict[str, Any]], model: str | None = None) -> str:
        messages, system = self._prepare_messages(prompt)

        model = model or self.model_name
        if not model:
            raise ValueError("Model name is required for Bedrock client.")

        request = {
            "modelId": model,
            "messages": messages,
        }
        if system:
            request["system"] = [{"text": system}]

        response = self.client.converse(**request)
        self._track_cost(response, model)

        # Extract text from response content blocks
        output = response.get("output", {})
        message = output.get("message", {})
        content = message.get("content", [])
        text_parts = [block["text"] for block in content if "text" in block]
        return "".join(text_parts)

    async def acompletion(
        self, prompt: str | list[dict[str, Any]], model: str | None = None
    ) -> str:
        # boto3 is synchronous; wrap in a thread
        return await asyncio.to_thread(self.completion, prompt, model)

    def _prepare_messages(
        self, prompt: str | list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], str | None]:
        """Prepare messages for Bedrock Converse API."""
        system = None

        if isinstance(prompt, str):
            messages = [{"role": "user", "content": [{"text": prompt}]}]
        elif isinstance(prompt, list) and all(isinstance(item, dict) for item in prompt):
            messages = []
            for msg in prompt:
                role = msg.get("role")
                content = msg.get("content", "")
                if role == "system":
                    system = content
                else:
                    messages.append({
                        "role": role,
                        "content": [{"text": content}],
                    })
        else:
            raise ValueError(f"Invalid prompt type: {type(prompt)}")

        return messages, system

    def _track_cost(self, response: dict, model: str):
        self.model_call_counts[model] += 1

        usage = response.get("usage", {})
        input_tokens = usage.get("inputTokens", 0)
        output_tokens = usage.get("outputTokens", 0)

        self.model_input_tokens[model] += input_tokens
        self.model_output_tokens[model] += output_tokens
        self.model_total_tokens[model] += input_tokens + output_tokens

        self.last_prompt_tokens = input_tokens
        self.last_completion_tokens = output_tokens

    def get_usage_summary(self) -> UsageSummary:
        model_summaries = {}
        for model in self.model_call_counts:
            model_summaries[model] = ModelUsageSummary(
                total_calls=self.model_call_counts[model],
                total_input_tokens=self.model_input_tokens[model],
                total_output_tokens=self.model_output_tokens[model],
            )
        return UsageSummary(model_usage_summaries=model_summaries)

    def get_last_usage(self) -> ModelUsageSummary:
        return ModelUsageSummary(
            total_calls=1,
            total_input_tokens=self.last_prompt_tokens,
            total_output_tokens=self.last_completion_tokens,
        )
