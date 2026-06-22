"""CLI smoke tests: every subcommand runs and prints the expected fields."""

import pytest

from neurotrace.cli import main


def test_attribute(capsys):
    main(["attribute", "--method", "patching", "--circuit", "confounded", "--seed", "0"])
    out = capsys.readouterr().out
    assert "method" in out and "auroc" in out and "patching" in out


def test_compare(capsys):
    main(["compare", "--circuit", "suppressor", "--seed", "0", "--samples", "256"])
    out = capsys.readouterr().out
    for name in ("correlation", "gradient", "patching", "integrated_gradients"):
        assert name in out


def test_circuits(capsys):
    main(["circuits"])
    out = capsys.readouterr().out
    assert "clean" in out and "confounded" in out and "suppressor" in out


def test_requires_subcommand():
    with pytest.raises(SystemExit):
        main([])
