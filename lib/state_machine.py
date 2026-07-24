from dataclasses import dataclass
from typing import Callable

from .models import UdaPlayState


@dataclass(frozen=True)
class Step:
    name: str
    action: Callable[[UdaPlayState], UdaPlayState]


class StateMachine:
    """Minimal explicit graph executor for the agent workflow."""

    def __init__(self):
        self.steps: dict[str, Step] = {}
        self.edges: dict[str, Callable[[UdaPlayState], str]] = {}

    def add_step(self, step: Step) -> None:
        if step.name in {"__entry__", "__termination__"}:
            raise ValueError("Reserved state-machine step name")
        self.steps[step.name] = step

    def connect(self, source: str, target: str) -> None:
        self.edges[source] = lambda state, selected=target: selected

    def connect_conditional(
        self, source: str, chooser: Callable[[UdaPlayState], str]
    ) -> None:
        self.edges[source] = chooser

    def run(self, initial_state: UdaPlayState) -> UdaPlayState:
        state = initial_state
        current = "__entry__"
        visited = 0
        while current != "__termination__":
            if current not in self.edges:
                raise RuntimeError(f"No transition configured from {current}")
            current = self.edges[current](state)
            if current == "__termination__":
                break
            if current not in self.steps:
                raise RuntimeError(f"Unknown state-machine step: {current}")
            state = self.steps[current].action(state)
            visited += 1
            if visited > 50:
                raise RuntimeError("State machine exceeded 50 steps")
        return state

