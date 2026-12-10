"""Generated gRPC stubs for kagent's private runtime API (regenerate with ``scripts/gen_substrate_stubs.py``).

The ``lf.a2a.v1`` messages the task store uses are defined by the a2a-sdk, which registers them in the default
protobuf descriptor pool. Importing its module first is what lets the generated ``task_store_pb2`` resolve them.
"""

from a2a.types import a2a_pb2 as _a2a_pb2  # noqa: F401  (registers lf.a2a.v1 before the generated modules load)

from orchestrator_agent.substrate.stubs import bootstrap_pb2, bootstrap_pb2_grpc, task_store_pb2, task_store_pb2_grpc

__all__ = ["bootstrap_pb2", "bootstrap_pb2_grpc", "task_store_pb2", "task_store_pb2_grpc"]
