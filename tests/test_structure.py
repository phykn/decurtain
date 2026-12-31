import inspect
from pathlib import Path

from decurtain import UniversalStripeRemover, decurtain, preprocess

ROOT = Path(__file__).resolve().parents[1] / "src" / "decurtain"


def _read(relative_path: str) -> str:
    return (ROOT / relative_path).read_text(encoding="utf-8")


def test_declared_python_version_matches_annotation_syntax() -> None:
    pyproject = (ROOT.parents[1] / "pyproject.toml").read_text(encoding="utf-8")

    assert 'requires-python = ">=3.10"' in pyproject


def test_public_api_stays_small_and_stable() -> None:
    assert tuple(inspect.signature(decurtain).parameters) == (
        "image",
        "process_size",
        "proj",
    )
    assert tuple(inspect.signature(UniversalStripeRemover).parameters) == (
        "mu1",
        "mu2",
        "device",
        "directions",
    )


def test_public_wrapper_owns_image_io_not_solver_resolution() -> None:
    source = _read("ops.py")

    assert "from .automatic import automatic_clean" in source
    assert "UniversalStripeRemover" not in source
    assert "process_size=process_size_value" in source


def test_adaptive_modules_have_distinct_analysis_profile_and_structure_owners() -> None:
    adaptive = ROOT / "adaptive"
    analysis = (adaptive / "analysis.py").read_text(encoding="utf-8")
    profiles = (adaptive / "profiles.py").read_text(encoding="utf-8")
    structure = (adaptive / "structure.py").read_text(encoding="utf-8")

    assert not (adaptive / "preprocess.py").exists()
    assert not (adaptive / "stripe.py").exists()
    assert "def extract_high_pass(" in analysis
    assert "def make_profile(" in profiles
    assert "from .profiles import" in structure
    assert "from .structure import" not in profiles


def test_core_keeps_solver_and_tiling_responsibilities_separate() -> None:
    core = ROOT / "core"
    remover = (core / "remover.py").read_text(encoding="utf-8")
    solver = (core / "solver.py").read_text(encoding="utf-8")
    operators = (core / "operators.py").read_text(encoding="utf-8")
    tiling = (core / "tiling.py").read_text(encoding="utf-8")

    assert "from .solver import SolveResult, solve_pdhg" in remover
    assert "from .tiling import TileGrid" in remover
    assert "from .operators import" in solver
    assert "remover" not in solver
    assert "tiling" not in solver
    assert "solver" not in operators
    assert "solver" not in tiling
    assert "remover" not in tiling
    assert "automatic" not in remover + solver + operators + tiling


def test_preprocess_helpers_stay_available() -> None:
    assert preprocess.validate_process_size(None) is None
    assert callable(preprocess.rgb_to_luma)


def test_source_modules_use_direct_relative_imports() -> None:
    for path in ROOT.rglob("*.py"):
        if path.name == "constants.py":
            continue
        source = path.read_text(encoding="utf-8")
        assert "from . import " not in source
        assert "from . import constants" not in source


def test_source_files_avoid_future_imports_and_all_exports() -> None:
    for path in ROOT.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert "from __future__" not in source
        assert "__all__" not in source
