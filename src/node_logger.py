"""Node execution logging utilities."""

from __future__ import annotations

import functools
from typing import Any, Callable

from src.context import get_current_run_logger


def log_node_execution(stage: str, get_provider: Callable[[dict], str] | None = None):
    """Decorator to log node execution with model selection info.

    Args:
        stage: Node name (e.g., "deep_analysis", "draft")
        get_provider: Optional function to extract provider name from state
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        async def wrapper(state: dict[str, Any], config: Any) -> dict[str, Any]:
            logger = get_current_run_logger()

            # Log start
            provider = get_provider(state) if get_provider else None
            if logger:
                logger.log_event(
                    stage=stage,
                    status="start",
                    provider=provider
                )

            # Execute node
            try:
                result = await func(state, config)

                # Log completion
                if logger:
                    logger.log_event(
                        stage=stage,
                        status="ok",
                        provider=provider
                    )

                return result

            except Exception as e:
                # Log error
                if logger:
                    logger.log_event(
                        stage=stage,
                        status="error",
                        provider=provider,
                        error=str(e)
                    )
                raise

        return wrapper
    return decorator


def log_stage_model(stage: str, provider: str) -> None:
    """Log which model is being used for a stage."""
    logger = get_current_run_logger()
    if logger:
        logger.log_event(
            stage=f"{stage}_model",
            status="selected",
            provider=provider
        )
