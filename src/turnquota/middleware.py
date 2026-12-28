"""Turn-scoped model call quota middleware (the reference repair).

Consumption is stored in LangGraph graph state, so it survives human-in-the-loop
interrupts and resumes through the checkpointer.  It is reset only when the
externally supplied ``config["configurable"]["turn_id"]`` changes.  Missing or
empty turn identifiers fail closed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware.types import PrivateStateAttr, hook_config
from langchain_core.messages import AIMessage
from langgraph.config import get_config

if TYPE_CHECKING:
    from langgraph.runtime import Runtime


class TurnQuotaState(AgentState[Any]):
    """Agent state extended with checkpointed logical-turn accounting fields."""

    turn_quota_turn_id: NotRequired[Annotated[str, PrivateStateAttr]]
    turn_quota_count: NotRequired[Annotated[int, PrivateStateAttr]]


def external_turn_id() -> str:
    """Read and validate the externally supplied turn identifier from runtime config."""

    config = get_config()
    configurable = config.get("configurable") or {}
    turn_id = configurable.get("turn_id")
    if not isinstance(turn_id, str) or not turn_id:
        msg = (
            "TurnQuotaMiddleware requires an externally supplied non-empty string "
            "config['configurable']['turn_id']"
        )
        raise ValueError(msg)
    return turn_id


class TurnQuotaMiddleware(AgentMiddleware[TurnQuotaState, Any, Any]):
    """Enforce a per-logical-turn cap on model calls.

    State is checkpointed, so model calls consumed before an approval interrupt
    remain counted when the turn resumes.  A new turn starts only when the caller
    supplies a different ``turn_id``; nothing else resets the counter.
    """

    state_schema = TurnQuotaState

    def __init__(self, cap: int) -> None:
        super().__init__()
        if not isinstance(cap, int) or isinstance(cap, bool) or cap < 1:
            msg = "TurnQuotaMiddleware cap must be a positive integer"
            raise ValueError(msg)
        self.cap = cap

    def _count_for_current_turn(self, state: TurnQuotaState, turn_id: str) -> int:
        stored_turn = state.get("turn_quota_turn_id")
        if stored_turn != turn_id:
            return 0
        return int(state.get("turn_quota_count", 0))

    @hook_config(can_jump_to=["end"])
    def before_model(
        self, state: TurnQuotaState, runtime: Runtime[Any]
    ) -> dict[str, Any] | None:
        """Block a model call when the current logical turn already spent its cap."""

        del runtime
        turn_id = external_turn_id()
        count = self._count_for_current_turn(state, turn_id)
        if count >= self.cap:
            message = AIMessage(
                content=(
                    f"Turn model call quota exceeded: {count}/{self.cap} "
                    f"model calls used in turn '{turn_id}'"
                )
            )
            return {"jump_to": "end", "messages": [message]}
        return None

    def after_model(
        self, state: TurnQuotaState, runtime: Runtime[Any]
    ) -> dict[str, Any] | None:
        """Increment checkpointed consumption for the current logical turn."""

        del runtime
        turn_id = external_turn_id()
        count = self._count_for_current_turn(state, turn_id)
        return {"turn_quota_turn_id": turn_id, "turn_quota_count": count + 1}
