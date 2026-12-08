"""Compact the Qwen episode history only after a provider context rejection."""

import logging

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import ModelContextWindowExceededError, RetryModelRequest

from compact_history import compact_history


class CompactAtLimit(AbstractCapability):
    async def on_model_request_error(self, ctx, *, request_context, error):
        if not isinstance(error, ModelContextWindowExceededError) or request_context.attempt != 1:
            raise error

        reduced = compact_history(list(ctx.messages))
        if reduced == ctx.messages:
            raise error

        logging.getLogger(__name__).info(
            "Context limit reached at step %s; compacting %s messages to %s and retrying the same request.",
            ctx.run_step, len(ctx.messages), len(reduced),
        )
        # Future turns append to this reduced prefix until the next rejection.
        ctx.messages[:] = reduced
        raise RetryModelRequest() from error

    async def prepare_model_request(self, ctx, request_context):
        # The SDK otherwise restores the original wire payload on a same-step retry.
        if request_context.attempt > 1:
            request_context.messages = list(ctx.messages)
        return request_context
