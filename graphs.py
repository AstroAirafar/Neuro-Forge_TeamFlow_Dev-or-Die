"""The three multi-agent graphs. The agents, tools and schemas are identical; only the edges change.

sequential: order -> shipping -> policy -> reviewer -> verifier          (safe, slowest)
parallel:   order, shipping, policy all start at once -> reviewer -> verifier
            (fastest, but the policy checker starts before the facts it needs exist)
hybrid:     (order || shipping) -> policy -> reviewer -> verifier
            (parallel only where it is safe: both lookups need just the order ID)

Every mode ends with the verifier loop: a rejected draft goes back to the
reviewer at most twice; after that the case is escalated to a person.

Run `python graphs.py` to export the LangGraph-generated Mermaid diagrams to docs/graphs/.
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

import config as cfg
from agents import order_analyst, policy_checker, resolution_reviewer, route_after_verifier, shipping_analyst, verifier
from state import CaseState


def build_graph(mode: str, with_verifier: bool = True):
    g = StateGraph(CaseState)
    g.add_node("order_analyst", order_analyst)
    g.add_node("shipping_analyst", shipping_analyst)
    g.add_node("policy_checker", policy_checker)
    g.add_node("resolution_reviewer", resolution_reviewer)

    if mode == "sequential":
        g.add_edge(START, "order_analyst")
        g.add_edge("order_analyst", "shipping_analyst")
        g.add_edge("shipping_analyst", "policy_checker")
        g.add_edge("policy_checker", "resolution_reviewer")
    elif mode == "parallel":
        for node in ("order_analyst", "shipping_analyst", "policy_checker"):
            g.add_edge(START, node)  # all three start together
        g.add_edge(["order_analyst", "shipping_analyst", "policy_checker"], "resolution_reviewer")  # waits for all
    elif mode == "hybrid":
        g.add_edge(START, "order_analyst")  # these two run in parallel:
        g.add_edge(START, "shipping_analyst")  # both need only the order ID
        g.add_edge(["order_analyst", "shipping_analyst"], "policy_checker")  # fan-in: waits for both
        g.add_edge("policy_checker", "resolution_reviewer")
    else:
        raise ValueError(f"unknown multi-agent mode '{mode}'")

    if with_verifier:
        g.add_node("verifier", verifier)
        g.add_edge("resolution_reviewer", "verifier")
        g.add_conditional_edges("verifier", route_after_verifier, {"retry": "resolution_reviewer", "done": END})
    else:
        g.add_edge("resolution_reviewer", END)
    return g.compile()


def build_sequential():
    return build_graph("sequential")


def build_parallel():
    return build_graph("parallel")


def build_hybrid():
    return build_graph("hybrid")


def export_mermaid() -> None:
    """Write the LangGraph-generated dependency diagrams (Mermaid) to docs/graphs/."""
    from offline_llm import OfflineChatModel
    from single_agent import build_single_agent_graph

    out = cfg.DOCS_DIR / "graphs"
    out.mkdir(parents=True, exist_ok=True)
    diagrams = {mode: build_graph(mode).get_graph().draw_mermaid() for mode in ("sequential", "parallel", "hybrid")}
    diagrams["single"] = build_single_agent_graph(OfflineChatModel(time_scale=0)).get_graph().draw_mermaid()
    for mode, text in diagrams.items():
        path = out / f"{mode}.mmd"
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path.relative_to(cfg.ROOT)}")


if __name__ == "__main__":
    export_mermaid()
