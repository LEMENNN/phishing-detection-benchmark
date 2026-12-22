from typer.testing import CliRunner

from phishbench import __version__
from phishbench.cli import app

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_unimplemented_command_fails_cleanly() -> None:
    result = runner.invoke(app, ["predict", "hello"])
    assert result.exit_code == 1
