"""Agent state definition."""

from typing import Annotated
from langgraph.graph import MessagesState


# MessagesState already provides:
#   messages: Annotated[list[AnyMessage], add_messages]
# We subclass it so we can add more fields later without breaking anything.

class AgentState(MessagesState):
    """Global agent state. Currently only holds LangChain messages."""
    pass
