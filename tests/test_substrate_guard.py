# Copyright 2019-2025 SURF, GÉANT.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import subprocess
import sys

import pytest

IMPORT_GUARD = (
    "import sys, orchestrator_agent.app; "
    "loaded = [m for m in sys.modules if m == 'orchestrator_agent.substrate' "
    "or m.startswith('orchestrator_agent.substrate.')]; "
    "assert not loaded, loaded"
)


def test_importing_the_app_without_agent_mode_loads_no_substrate_code():
    env = {k: v for k, v in os.environ.items() if k != "AGENT_MODE"}
    env["DATABASE_URI"] = "postgresql://user:pass@localhost:5432/db"

    # The command is this interpreter and a constant script.
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-I", "-c", IMPORT_GUARD], env=env, capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr


# grpc (and grpc_health) blocked, as in the default image, which is built without the `substrate` extra.
WITHOUT_GRPC = ("grpc", "grpc_health")
MISSING_EXTRA = "RuntimeError: AGENT_MODE=substrate needs the 'substrate' extra (the -substrate image)"
OWN_MODULE = "orchestrator_agent.substrate.bootstrap"


@pytest.mark.parametrize(
    ("mode", "blocked", "returncode", "last_line"),
    [
        pytest.param("standalone", WITHOUT_GRPC, 0, "app built", id="standalone-needs-no-grpc"),
        pytest.param("substrate", WITHOUT_GRPC, 1, MISSING_EXTRA, id="substrate-names-the-missing-extra"),
        # Only the extra's modules are taken for a missing extra; a module of our own that is missing is not hidden.
        pytest.param(
            "substrate",
            (OWN_MODULE,),
            1,
            f"ModuleNotFoundError: import of {OWN_MODULE} halted; None in sys.modules",
            id="a-missing-module-of-our-own-is-not-hidden",
        ),
    ],
)
def test_starting_without_the_substrate_extra(
    mode: str, blocked: tuple[str, ...], returncode: int, last_line: str
) -> None:
    env = {k: v for k, v in os.environ.items() if k != "AGENT_MODE"}
    env |= {"DATABASE_URI": "postgresql://user:pass@localhost:5432/db", "AGENT_MODE": mode}
    script = (
        f"import sys; sys.modules.update(dict.fromkeys({blocked!r})); import orchestrator_agent.app; print('app built')"
    )

    # The command is this interpreter and a script built from constants.
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-I", "-c", script], env=env, capture_output=True, text=True, timeout=120
    )

    output = (result.stdout if returncode == 0 else result.stderr).strip().splitlines()
    assert (result.returncode, output[-1]) == (returncode, last_line), result.stderr
