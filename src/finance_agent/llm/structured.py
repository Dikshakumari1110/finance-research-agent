"""Typed structured-output calls with consistent error handling."""

from __future__ import annotations

import time
from typing import Any, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from finance_agent.exceptions import LLMResponseError, summarize_validation_errors
from finance_agent.logging_config import get_logger

logger = get_logger(__name__)

SchemaT = TypeVar("SchemaT", bound=BaseModel)

#: Chat model classes that support native JSON-schema structured outputs.
#: Anthropic's default (forced tool calling) is not supported by its newest models,
#: so we opt in explicitly. Other models keep their default method.
_JSON_SCHEMA_MODELS = frozenset({"ChatOpenAI", "AzureChatOpenAI", "ChatAnthropic"})


def structured_output_options(llm: BaseChatModel) -> dict[str, Any]:
    """Provider-specific arguments for ``with_structured_output``."""
    if type(llm).__name__ in _JSON_SCHEMA_MODELS:
        return {"method": "json_schema"}
    return {}


async def invoke_structured(
    llm: BaseChatModel,
    schema: type[SchemaT],
    *,
    system_prompt: str,
    user_prompt: str,
    operation: str,
) -> SchemaT:
    """Call ``llm`` and parse its answer into ``schema``.

    Args:
        llm: Any LangChain chat model that supports structured output.
        schema: The Pydantic model the answer must conform to.
        system_prompt: Role and rules for the model.
        user_prompt: The task-specific input.
        operation: Short label used in logs and error messages.

    Raises:
        LLMResponseError: if the provider fails or the output does not validate.
    """
    started = time.perf_counter()
    try:
        runnable = llm.with_structured_output(schema, **structured_output_options(llm))
        result = await runnable.ainvoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )
        parsed = result if isinstance(result, schema) else schema.model_validate(result)
    except ValidationError as exc:
        raise LLMResponseError(
            f"{operation}: model output did not match {schema.__name__}",
            details={"errors": summarize_validation_errors(exc, limit=5)},
        ) from exc
    except LLMResponseError:
        raise
    except Exception as exc:
        raise LLMResponseError(f"{operation}: language model call failed: {exc}") from exc

    logger.debug(
        "Structured LLM call complete",
        extra={"operation": operation, "elapsed_ms": int((time.perf_counter() - started) * 1000)},
    )
    return parsed
