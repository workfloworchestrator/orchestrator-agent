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

"""Optional OpenTelemetry tracing for the orchestrator agent: Langfuse, or plain OTLP export.

Langfuse, the OpenTelemetry SDK and pydantic-ai's instrumentation are imported lazily so this module
stays importable without the optional ``langfuse`` / ``otel`` extras installed. Every failure
mode (extra missing, missing/invalid credentials, auth failure, unsupported protocol) degrades to
"no tracing" and never prevents the application from starting.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import structlog

from orchestrator_agent.settings import agent_settings

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SpanExporter

logger = structlog.get_logger(__name__)

# The service name of the spans, unless OTEL_SERVICE_NAME or OTEL_RESOURCE_ATTRIBUTES set one.
DEFAULT_SERVICE_NAME = "orchestrator-agent"


def configure_langfuse() -> object | None:
    """Enable Langfuse OTel tracing if configured.

    Returns the Langfuse client when tracing is active, or ``None`` when disabled
    or unavailable. Credentials and host are read by the langfuse SDK from the
    LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_HOST environment variables.
    """
    if not agent_settings.LANGFUSE_ENABLED:
        return None

    try:
        from langfuse import get_client
        from pydantic_ai import Agent
    except ImportError:
        logger.error("LANGFUSE_ENABLED is set but the 'langfuse' extra is not installed; tracing disabled")
        return None

    client = get_client()
    if not client.auth_check():
        logger.warning("Langfuse auth check failed; tracing disabled. Check LANGFUSE_* environment variables")
        return None

    Agent.instrument_all()
    logger.info("Langfuse tracing enabled")
    return client


def shutdown_langfuse(client: object) -> None:
    """Flush any pending spans to Langfuse on shutdown."""
    client.flush()  # type: ignore[attr-defined]


def configure_otel() -> TracerProvider | None:
    """Enable plain OTLP tracing if configured.

    Langfuse takes precedence: with LANGFUSE_ENABLED set this logs a warning and does nothing, because Langfuse
    installs its own tracer provider and two exporters for the same spans would send every span twice.

    Returns the tracer provider when tracing is active, or ``None`` when disabled or unavailable. The exporter,
    its endpoint and the resource are configured by the standard OpenTelemetry environment variables:
    OTEL_EXPORTER_OTLP_ENDPOINT / OTEL_EXPORTER_OTLP_TRACES_ENDPOINT, OTEL_EXPORTER_OTLP_PROTOCOL
    (``http/protobuf``, the default, or ``grpc`` when ``opentelemetry-exporter-otlp-proto-grpc`` is installed),
    OTEL_EXPORTER_OTLP_HEADERS, OTEL_SERVICE_NAME and OTEL_RESOURCE_ATTRIBUTES.
    """
    if not agent_settings.OTEL_ENABLED:
        return None

    if agent_settings.LANGFUSE_ENABLED:
        logger.warning("OTEL_ENABLED and LANGFUSE_ENABLED are both set; LANGFUSE_ENABLED wins, OTLP tracing disabled")
        return None

    try:
        from opentelemetry import trace
        from opentelemetry.sdk.resources import SERVICE_NAME, Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from pydantic_ai import Agent
        from pydantic_ai.models.instrumented import InstrumentationSettings

        exporter = _otlp_span_exporter()
    except ImportError:
        logger.error(
            "OTEL_ENABLED is set but the OpenTelemetry SDK or OTLP exporter is not installed "
            "(install the 'otel' or 'langfuse' extra); tracing disabled"
        )
        return None
    except ValueError as error:
        logger.error("OTEL_ENABLED is set but the exporter cannot be configured; tracing disabled", reason=str(error))
        return None

    resource = Resource.create()  # reads OTEL_SERVICE_NAME and OTEL_RESOURCE_ATTRIBUTES
    if str(resource.attributes.get(SERVICE_NAME, "")).startswith("unknown_service"):
        resource = resource.merge(Resource({SERVICE_NAME: DEFAULT_SERVICE_NAME}))

    provider = TracerProvider(resource=resource)
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    # The provider is also handed over explicitly: the global one can be set only once per process.
    Agent.instrument_all(InstrumentationSettings(tracer_provider=provider))
    logger.info("OTLP tracing enabled", service_name=resource.attributes.get(SERVICE_NAME))
    return provider


def _otlp_span_exporter() -> SpanExporter:
    """The OTLP span exporter for OTEL_EXPORTER_OTLP_[TRACES_]PROTOCOL; it reads its endpoint and headers itself.

    Raises:
        ImportError: the exporter package of the protocol is not installed.
        ValueError: the protocol is one the Python exporters do not support.
    """
    protocol = (
        os.environ.get("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL") or os.environ.get("OTEL_EXPORTER_OTLP_PROTOCOL") or ""
    ).strip() or "http/protobuf"
    match protocol:
        case "http/protobuf":
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        case "grpc":
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (  # type: ignore[no-redef]
                OTLPSpanExporter,
            )
        case _:
            raise ValueError(f"unsupported OTLP protocol {protocol!r}: use 'http/protobuf' or 'grpc'")
    return OTLPSpanExporter()


def shutdown_otel(provider: TracerProvider) -> None:
    """Flush pending spans to the OTLP endpoint and stop the exporter on shutdown."""
    provider.shutdown()
