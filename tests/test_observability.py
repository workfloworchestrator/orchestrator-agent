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
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from opentelemetry import trace
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.trace import TracerProvider
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from structlog.testing import capture_logs

from orchestrator_agent import observability
from orchestrator_agent.settings import AgentSettings


def _install_fake_langfuse(monkeypatch, *, auth_ok: bool) -> MagicMock:
    """Inject a fake `langfuse` module exposing get_client(); return the client mock."""
    client = MagicMock()
    client.auth_check.return_value = auth_ok
    fake_module = SimpleNamespace(get_client=lambda: client)
    monkeypatch.setitem(sys.modules, "langfuse", fake_module)
    return client


def test_configure_returns_none_when_disabled(monkeypatch):
    monkeypatch.setattr(observability.agent_settings, "LANGFUSE_ENABLED", False)
    instrument = MagicMock()
    monkeypatch.setattr("pydantic_ai.Agent.instrument_all", instrument)

    assert observability.configure_langfuse() is None
    instrument.assert_not_called()


def test_configure_returns_none_when_extra_missing(monkeypatch):
    monkeypatch.setattr(observability.agent_settings, "LANGFUSE_ENABLED", True)
    # Setting the module to None forces `import langfuse` to raise ImportError.
    monkeypatch.setitem(sys.modules, "langfuse", None)

    assert observability.configure_langfuse() is None


def test_configure_returns_none_when_auth_fails(monkeypatch):
    monkeypatch.setattr(observability.agent_settings, "LANGFUSE_ENABLED", True)
    client = _install_fake_langfuse(monkeypatch, auth_ok=False)
    instrument = MagicMock()
    monkeypatch.setattr("pydantic_ai.Agent.instrument_all", instrument)

    assert observability.configure_langfuse() is None
    client.auth_check.assert_called_once()
    instrument.assert_not_called()


def test_configure_instruments_and_returns_client_on_success(monkeypatch):
    monkeypatch.setattr(observability.agent_settings, "LANGFUSE_ENABLED", True)
    client = _install_fake_langfuse(monkeypatch, auth_ok=True)
    instrument = MagicMock()
    monkeypatch.setattr("pydantic_ai.Agent.instrument_all", instrument)

    result = observability.configure_langfuse()

    assert result is client
    instrument.assert_called_once_with()


def test_shutdown_flushes_client():
    client = MagicMock()
    observability.shutdown_langfuse(client)
    client.flush.assert_called_once_with()


# --- OTEL_ENABLED: plain OTLP export -------------------------------------------------------------------------------


class _OtlpReceiver:
    """A minimal in-process OTLP/HTTP collector: keeps the span requests it is sent."""

    def __init__(self) -> None:
        self.requests: list[ExportTraceServiceRequest] = []
        self.paths: list[str] = []
        receiver = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                request = ExportTraceServiceRequest()
                request.ParseFromString(body)
                receiver.requests.append(request)
                receiver.paths.append(self.path)
                self.send_response(200)
                self.send_header("Content-Type", "application/x-protobuf")
                self.end_headers()

            def log_message(self, *args: object) -> None:
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.server.server_port}"

    @property
    def resource_attributes(self) -> dict[str, str]:
        return {
            attribute.key: attribute.value.string_value
            for request in self.requests
            for spans in request.resource_spans
            for attribute in spans.resource.attributes
        }

    @property
    def span_names(self) -> list[str]:
        return [
            span.name
            for request in self.requests
            for resource_spans in request.resource_spans
            for scope_spans in resource_spans.scope_spans
            for span in scope_spans.spans
        ]


@pytest.fixture
def receiver():
    receiver = _OtlpReceiver()
    receiver.thread.start()
    yield receiver
    receiver.server.shutdown()
    receiver.server.server_close()


@pytest.fixture
def otel_settings(monkeypatch):
    """Turn OTEL_ENABLED on and Langfuse off, hide the machine's OTEL_* variables, and restore process-wide state.

    The state is the global tracer provider and pydantic-ai's default instrumentation.
    """
    for name in [name for name in os.environ if name.startswith("OTEL_")]:
        monkeypatch.delenv(name)
    monkeypatch.setattr(observability.agent_settings, "OTEL_ENABLED", True)
    monkeypatch.setattr(observability.agent_settings, "LANGFUSE_ENABLED", False)
    # The global tracer provider can be set once per process: let every test set it.
    monkeypatch.setattr(trace, "_TRACER_PROVIDER", None)
    monkeypatch.setattr(trace._TRACER_PROVIDER_SET_ONCE, "_done", False)
    previous = Agent._instrument_default
    yield
    Agent.instrument_all(previous)


def _agent_calling_a_tool() -> Agent:
    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart("there are 3")])
        return ModelResponse(parts=[ToolCallPart("count_subscriptions", {"status": "active"})])

    agent = Agent(FunctionModel(model))

    @agent.tool_plain
    def count_subscriptions(status: str) -> int:
        return 3

    return agent


@pytest.mark.parametrize(
    ("environment", "service_name"),
    [
        pytest.param({}, "orchestrator-agent", id="default-service-name"),
        pytest.param({"OTEL_SERVICE_NAME": "my-agent"}, "my-agent", id="service-name-variable"),
        pytest.param(
            {"OTEL_RESOURCE_ATTRIBUTES": "service.name=from-attributes,deployment.environment=test"},
            "from-attributes",
            id="resource-attributes",
        ),
    ],
)
def test_otel_exports_model_and_tool_spans_to_an_otlp_endpoint(
    monkeypatch, otel_settings, receiver, environment, service_name
):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", receiver.endpoint)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    provider = observability.configure_otel()
    assert provider is not None
    assert trace.get_tracer_provider() is provider

    result = _agent_calling_a_tool().run_sync("how many active subscriptions are there?")
    observability.shutdown_otel(provider)  # flushes the batch

    assert result.output == "there are 3"
    assert receiver.resource_attributes["service.name"] == service_name
    assert {"execute_tool count_subscriptions", "invoke_agent agent"} <= set(receiver.span_names)
    assert any(name.startswith("chat ") for name in receiver.span_names)


def test_otel_traces_endpoint_variable_is_used_as_is(monkeypatch, otel_settings, receiver):
    # The signal-specific variable names the full URL, without the /v1/traces suffix of the generic one.
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", f"{receiver.endpoint}/custom/path")

    provider = observability.configure_otel()
    assert provider is not None
    _agent_calling_a_tool().run_sync("count")
    observability.shutdown_otel(provider)

    assert receiver.paths == ["/custom/path"]
    assert "execute_tool count_subscriptions" in receiver.span_names


def test_otel_disabled_installs_nothing(monkeypatch, otel_settings):
    monkeypatch.setattr(observability.agent_settings, "OTEL_ENABLED", False)

    assert observability.configure_otel() is None
    assert not isinstance(trace.get_tracer_provider(), TracerProvider)
    assert Agent._instrument_default is False


@pytest.mark.parametrize(
    ("blocked_module", "protocol"),
    [
        pytest.param("opentelemetry.sdk.trace", None, id="sdk-missing"),
        pytest.param("opentelemetry.exporter.otlp.proto.http.trace_exporter", None, id="http-exporter-missing"),
        pytest.param("opentelemetry.exporter.otlp.proto.grpc.trace_exporter", "grpc", id="grpc-exporter-missing"),
    ],
)
def test_otel_missing_extra_logs_an_error_and_continues(monkeypatch, otel_settings, blocked_module, protocol):
    # None in sys.modules makes the import raise ImportError.
    monkeypatch.setitem(sys.modules, blocked_module, None)
    if protocol:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", protocol)

    with capture_logs() as logs:
        assert observability.configure_otel() is None

    assert [log["log_level"] for log in logs] == ["error"]
    assert "extra" in logs[0]["event"]
    assert Agent._instrument_default is False


def test_otel_unsupported_protocol_logs_an_error_and_continues(monkeypatch, otel_settings):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", "http/json")

    with capture_logs() as logs:
        assert observability.configure_otel() is None

    assert [log["log_level"] for log in logs] == ["error"]
    assert "http/json" in logs[0]["reason"]


def test_otel_yields_to_langfuse_when_both_are_enabled(monkeypatch, otel_settings):
    monkeypatch.setattr(observability.agent_settings, "LANGFUSE_ENABLED", True)

    with capture_logs() as logs:
        assert observability.configure_otel() is None

    assert [log["log_level"] for log in logs] == ["warning"]
    assert not isinstance(trace.get_tracer_provider(), TracerProvider)
    assert Agent._instrument_default is False


def test_otel_enabled_defaults_to_off_and_reads_the_environment():
    assert AgentSettings().OTEL_ENABLED is False
    with patch.dict("os.environ", {"OTEL_ENABLED": "true"}):
        assert AgentSettings().OTEL_ENABLED is True
