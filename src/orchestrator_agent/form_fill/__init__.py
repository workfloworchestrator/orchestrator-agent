# Copyright 2019-2026 SURF, GÉANT.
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

"""Workflow form-fill: the model fills core's form page by page with the person; code keeps the machine.

The pages, the options and the start are code's (``skill``, ``pages``, ``session``); the model fills the
current page through the page tools (``tools``) under the form's instructions (``instructions``). The start
is the framework's tool approval: ``start_workflow`` stops the run until the person approved, which a
client shows as it shows any approval (over AG-UI, an interrupt).
"""

from orchestrator_agent.form_fill.capability import FormFillCapability
from orchestrator_agent.form_fill.ledger import StartLedger
from orchestrator_agent.form_fill.pages import CallTool
from orchestrator_agent.form_fill.skill import FormFillSkill


def build_form_fill_skill(ledger: StartLedger | None = None) -> FormFillSkill:
    """The skill as configured; with a ``ledger`` its approved starts are recorded, so a replay does not start twice."""
    return FormFillSkill(ledger=ledger)


__all__ = ["CallTool", "FormFillCapability", "FormFillSkill", "StartLedger", "build_form_fill_skill"]
