"""Graph wiring (supervisor pattern) and the checkpointer that makes conversations durable.

    START -> orchestrator -> {upload | respond | ...} -> END
"""

from dataclasses import dataclass

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.agents import edit, rag, respond, upload
from app.agents.common import Node
from app.agents.orchestrator import UPLOAD_ROUTE, make_orchestrator
from app.agents.state import AgentState
from app.core.config import get_settings


@dataclass(frozen=True)
class AgentSpec:
    node: Node
    description: str | None  # None = not chosen by the LLM router (deterministic route)


AGENTS: dict[str, AgentSpec] = {
    UPLOAD_ROUTE: AgentSpec(upload.upload_agent, None),
    "rag": AgentSpec(rag.rag_agent, rag.DESCRIPTION),
    "edit": AgentSpec(edit.edit_agent, edit.DESCRIPTION),
    "respond": AgentSpec(respond.respond_agent, respond.DESCRIPTION),
}


def _route(state: AgentState) -> str:
    route = state.get("route")
    return route if route in AGENTS else END


def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    routable = {name: spec.description for name, spec in AGENTS.items() if spec.description}
    graph = StateGraph(AgentState)
    graph.add_node("orchestrator", make_orchestrator(routable))
    for name, spec in AGENTS.items():
        graph.add_node(name, spec.node)
        graph.add_edge(name, END)
    graph.add_edge(START, "orchestrator")
    graph.add_conditional_edges("orchestrator", _route, [*AGENTS, END])
    return graph.compile(checkpointer=checkpointer)


_pool: ConnectionPool | None = None
_graph: CompiledStateGraph | None = None


def init_graph() -> CompiledStateGraph:
    global _pool, _graph
    if _graph is None:
        conninfo = get_settings().database_url.replace("postgresql+psycopg://", "postgresql://")
        _pool = ConnectionPool(
            conninfo,
            max_size=10,
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
            open=True,
        )
        checkpointer = PostgresSaver(_pool)
        checkpointer.setup()
        _graph = build_graph(checkpointer)
    return _graph


def get_graph() -> CompiledStateGraph:
    return _graph or init_graph()


def close_graph() -> None:
    global _pool, _graph
    if _pool is not None:
        _pool.close()
    _pool, _graph = None, None
