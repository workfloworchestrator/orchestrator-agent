"""After ``test_logs.py`` (collected just before this file), the app's logging configuration is still in effect.

``test_logs.py`` resets structlog to its defaults around each of its tests. Its fixture must put back the configuration
it found: importing the app ran ``configure_logging()``, which renders a logged exception without the frames' locals,
and the tests collected after it (all of ``test_substrate_*`` among them) log exceptions through runs with large
locals. Run on its own this passes trivially; in the suite's order it fails if the fixture leaks the defaults.
"""

import structlog
from structlog.dev import ConsoleRenderer, plain_traceback

import orchestrator_agent.app  # noqa: F401 - importing the app runs configure_logging(), as in every other test


def test_a_logged_exception_is_still_rendered_without_locals_after_the_logging_tests() -> None:
    renderer = structlog.get_config()["processors"][-1]

    assert isinstance(renderer, ConsoleRenderer)
    assert renderer._exception_formatter is plain_traceback
