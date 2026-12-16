import pytest
from ssir_qoc.analysis.data import validate_termination

FATOL = "Convergence of the FoM (fatol)."
LIMIT = "Exceeded number of allowed function evaluations per direct search."

@pytest.mark.parametrize("count,status,reason,accepted", [
    (40000, "complete", LIMIT, True),
    (34144, "complete", FATOL, True),
    (40000, "complete", FATOL, True),
    (34144, "complete", LIMIT, False),
    (34144, "complete", "unknown", False),
    (34144, "interrupted", FATOL, False),
    (40000, "interrupted", LIMIT, False),
    (0, "complete", FATOL, False),
    (40001, "complete", LIMIT, False),
])
def test_termination(count,status,reason,accepted):
    m = {"total_function_evaluations": count, "publication_run_status": status, "termination_reason": reason}
    if accepted:
        assert validate_termination(m, 40000, "test") == count
    else:
        with pytest.raises(ValueError):
            validate_termination(m, 40000, "test")
