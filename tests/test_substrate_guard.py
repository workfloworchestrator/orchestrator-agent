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
