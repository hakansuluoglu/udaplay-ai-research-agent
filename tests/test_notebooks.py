import re

import nbformat


def test_solution_notebooks_have_required_structure(solution_dir):
    notebook_1_path = solution_dir / "Udaplay_01_solution_project.ipynb"
    notebook_2_path = solution_dir / "Udaplay_02_solution_project.ipynb"

    assert notebook_1_path.exists()
    assert notebook_2_path.exists()

    notebook_1 = nbformat.read(notebook_1_path, as_version=4)
    notebook_2 = nbformat.read(notebook_2_path, as_version=4)
    source_1 = "\n".join(cell.source for cell in notebook_1.cells)
    source_2 = "\n".join(cell.source for cell in notebook_2.cells)

    assert "VectorStoreManager" in source_1
    assert source_1.count("show_search(") >= 3
    for required in (
        "retrieve_game",
        "evaluate_retrieval",
        "game_web_search",
        "Who developed FIFA 21?",
        "What platforms was it released on?",
        "model_dump_json",
    ):
        assert required in source_2

    serialized = "\n".join(
        nbformat.writes(notebook) for notebook in (notebook_1, notebook_2)
    )
    assert re.search(r"sk-[A-Za-z0-9_-]{12,}", serialized) is None
    assert re.search(r"tvly-[A-Za-z0-9_-]{12,}", serialized) is None
