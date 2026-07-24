from lib.models import RetrievalEvaluation, RetrievedDocument, UdaPlayState
from lib.reporting import build_report, render_report
from lib.state_machine import StateMachine, Step


def _dataset_document():
    return RetrievedDocument(
        document_id="006",
        content="Pokémon Gold and Silver were released in 1999.",
        metadata={"source": "games/006.json", "name": "Pokémon Gold and Silver"},
        distance=0.05,
        similarity=0.95,
        collection_name="games",
        source_type="dataset",
        source="games/006.json",
    )


def test_report_contains_citation_schema_and_readable_output():
    report = build_report(
        question="When were Pokémon Gold and Silver released?",
        answer="Pokémon Gold and Silver were released in 1999.",
        documents=[_dataset_document()],
        evaluation=RetrievalEvaluation(
            useful=True,
            confidence=0.93,
            reason="The release year is present.",
        ),
        trace=["retrieve_game", "evaluate_retrieval", "build_report"],
        used_web_now=False,
        decision_summary="Internal evidence was accepted.",
    )

    assert report.confidence == "high"
    assert report.source_type == "dataset"
    assert report.citations[0].location == "games/006.json"
    assert "Sources:" in render_report(report)
    assert "games/006.json" in report.model_dump_json()


def test_state_machine_runs_explicit_conditional_route():
    state = UdaPlayState(session_id="s", original_question="q")
    machine = StateMachine()
    machine.add_step(
        Step(
            "prepare_query",
            lambda item: item.model_copy(update={"resolved_question": "resolved"}),
        )
    )
    machine.add_step(
        Step(
            "route",
            lambda item: item.model_copy(
                update={"tool_trace": [*item.tool_trace, "route"]}
            ),
        )
    )
    machine.connect("__entry__", "prepare_query")
    machine.connect("prepare_query", "route")
    machine.connect("route", "__termination__")

    final = machine.run(state)

    assert final.resolved_question == "resolved"
    assert final.tool_trace == ["route"]

