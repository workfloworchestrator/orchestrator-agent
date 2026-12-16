# kagent 1.0 Harness — Gate results

**Date run:**
**Cluster / kagent version:**
**Gate image digest:** `@sha256:`
**Run by:**

The gate app is `orchestrator_agent.substrate.gate:app` (see Task 8 of the plan). Each message appends to
`/data/gate/log.txt` and the task completes with that file's line count. Fill in every answer; if one contradicts the
design (no `/data`, no person-token carrier, the gateway rejects the runtime), stop and revise the design before Task 9.

## Questions

1. Did the Session start and answer a message (gateway accepted the runtime; task COMPLETED visible in kagent)?

   **Answer:**

2. Is `/data` mounted (the log file exists) and does a checkpoint restore bring back the log as of the checkpoint, and
   a fork the parent's log up to the checkpoint?

   **Answer:**

3. Which header names reach the runtime, does `authorization` hold a bearer, what is `x-user-id`? Which issuer (`iss`,
   with `aud` and `azp`) does that bearer name, and is it the person's OIDC provider rather than kagent's own (a
   platform credential the gateway or router stamps is not the person's token)? (The person-token carrier question.)

   **Answer:**

4. Which of Core, the LLM endpoint and Postgres can the Actor reach? How does a BYO Actor get an LLM key (ModelConfig
   placeholder injection or other)?

   **Answer:**

5. Delete the pod mid-turn: is the turn refused/aborted with the resend message; does a second SIGTERM end the process
   under uvicorn?

   **Answer:**

6. Does a concurrent second send get the busy refusal?

   **Answer:**

7. Workflow approval (send `approve`): does kagent activate its HITL extension on the send (`hitl: extension=True`) and
   show the `tool_approval_request` to the person? Does the answer come back on the same task, with the extension
   activated again, the decision under `https://kagent.dev/extensions/hitl/v1` (the reply's `hitl:` line), and the
   person's bearer (its `iss`) on the reply's `headers:` line?

   **Answer:**

8. Does Core accept a tool listing without a token (the agent's startup check, with `OAUTH2_OUTBOUND_ACTIVE=false`,
   which the owner accepted on 2026-12-14)? `200` from a tokenless MCP `initialize` and `tools/list`, or `401`/`403`
   (then the agent's startup fails)?

   **Answer:**

9. Does `/data` allow hard links (`ln` of a file on `/data` works; the agent places the record of each workflow start
   with one)?

   **Answer:**

## Decision

**Continue with Task 9 / revise the design:**
