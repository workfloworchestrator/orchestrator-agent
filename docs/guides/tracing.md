# How to trace the agent

This guide shows you how to send Pydantic AI's model and tool-call spans to [Langfuse](https://langfuse.com/) or
to any OpenTelemetry backend through an OTLP endpoint, such as an OpenTelemetry Collector. To learn what traces show and how they relate to evals, see
[Tracing and observability](../explanation/observability.md).

!!! warning "Traces contain your data"
    A trace holds the user's question, the prompts and everything the tools returned. If that data must stay in your
    infrastructure, [self-host Langfuse](https://langfuse.com/self-hosting) and point `LANGFUSE_HOST` at it, or
    export over OTLP to a collector inside your infrastructure.

## Steps

=== "Langfuse"

    1. In the agent checkout, install its optional integration:

        ```shell
        uv sync --locked --extra langfuse
        ```

        For the repository's Dockerfile, build with `--build-arg 'UV_EXTRA_ARGS=--extra langfuse'` to include the extra.

    2. Add these settings to the agent's `.env` or container environment:

        ```shell
        LANGFUSE_ENABLED=true
        LANGFUSE_PUBLIC_KEY=<public key>
        LANGFUSE_SECRET_KEY=<secret key>
        LANGFUSE_HOST=https://cloud.langfuse.com
        ```

    3. Restart the source process with the extra enabled and `.env` loaded:

        ```shell
        uv run --locked --extra langfuse --env-file .env \
          uvicorn orchestrator_agent.app:app --host 127.0.0.1 --port 8080
        ```

        For a container, recreate it with the image containing the extra and the updated environment.

=== "OTLP endpoint"

    The agent exports the spans itself, over OTLP, to the endpoint you name. It needs no Langfuse keys, and a collector
    in front of your tracing backend can route and filter them.

    1. In the agent checkout, install the optional integration:

        ```shell
        uv sync --locked --extra otel
        ```

        The `langfuse` extra contains the same packages, so the `-langfuse` container image supports both modes. For
        the repository's Dockerfile, build with `--build-arg 'UV_EXTRA_ARGS=--extra otel'`.

    2. Add these settings to the agent's `.env` or container environment:

        ```shell
        OTEL_ENABLED=true
        OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318
        OTEL_SERVICE_NAME=orchestrator-agent
        ```

        `OTEL_ENABLED` is the agent's own setting. Everything else is a standard
        [OpenTelemetry environment variable](https://opentelemetry.io/docs/languages/sdk-configuration/otlp-exporter/)
        that the exporter reads itself. `4318` is the usual OTLP/HTTP port of a collector. Add
        `OTEL_EXPORTER_OTLP_HEADERS` for an endpoint that needs authentication, and `OTEL_RESOURCE_ATTRIBUTES`, for
        example `deployment.environment=production`, to label the spans. Without `OTEL_SERVICE_NAME` or a
        `service.name` resource attribute, the service name is `orchestrator-agent`.

        The protocol is `http/protobuf` unless `OTEL_EXPORTER_OTLP_PROTOCOL` says `grpc`. gRPC needs the
        `opentelemetry-exporter-otlp-proto-grpc` package, which no extra installs.

    3. Restart the source process with the extra enabled and `.env` loaded:

        ```shell
        uv run --locked --extra otel --env-file .env \
          uvicorn orchestrator_agent.app:app --host 127.0.0.1 --port 8080
        ```

        For a container, recreate it with the image containing the extra and the updated environment.

    !!! note
        Set either `OTEL_ENABLED` or `LANGFUSE_ENABLED`, not both. With both set, `LANGFUSE_ENABLED` wins: the agent
        logs a warning and does not export over OTLP.

## Verify it works

=== "Langfuse"

    1. Check the agent's startup log for `Langfuse tracing enabled`.
        - If it logs `Langfuse auth check failed`, check the keys and `LANGFUSE_HOST`.
        - If it logs that the `langfuse` extra is not installed, install it and restart.
    2. Ask the agent a question, for example "How many active subscriptions are there?".
    3. Open your project's traces view in Langfuse and look for the new model run. Allow time for batched spans to
       arrive.
    4. Open the trace. It should show the model calls and each tool call, with the arguments the agent passed and
       what Orchestrator Core returned.

=== "OTLP endpoint"

    1. Check the agent's startup log for `OTLP tracing enabled`.
        - If it logs that the OpenTelemetry SDK or OTLP exporter is not installed, install the `otel` extra (or use
          the `-langfuse` image) and restart.
        - If it logs that the exporter cannot be configured, `OTEL_EXPORTER_OTLP_PROTOCOL` names a protocol the agent
          does not support. Use `http/protobuf` or `grpc`.
    2. Ask the agent a question, for example "How many active subscriptions are there?".
    3. In your backend, search for traces of the service `orchestrator-agent` (the `OTEL_SERVICE_NAME` you set).
    4. Open the trace and check the instrumented model calls and tools.

    If no trace arrives, check that the endpoint is reachable from the agent. The exporter retries in the background
    and logs a failed export as a warning; it never stops the agent.

## Reference

- [Configuration: observability](../reference/configuration.md#observability)
- [Tracing and observability](../explanation/observability.md)
- [Langfuse documentation](https://langfuse.com/docs)
- [Langfuse's Pydantic AI integration](https://langfuse.com/integrations/frameworks/pydantic-ai)
