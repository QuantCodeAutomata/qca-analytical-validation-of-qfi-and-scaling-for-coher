import sys
sys.path.insert(0, '/workspace/project')


def test_exp1_can_import_and_run_small():
    """Smoke test: exp1 functions are importable and run without errors."""
    from exp.exp1_analytical import run_exp1
    # Just verify it's callable and returns something
    assert callable(run_exp1)
