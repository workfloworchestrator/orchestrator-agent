# Runbook: check the kagent Harness on a cluster

This runbook is for the owner of a kagent 1.0 cluster. It has two parts that you run in order: **A**, a first check
with a throwaway app (the *gate*) that answers what the cluster has to settle before the agent can work, and **B**,
the *acceptance run* with the real agent. Background is in [How to run the agent as a kagent
Harness](kagent-harness.md).

!!! warning "Neither part has been run"
    Nothing in this runbook has been run on a cluster, and the commands for kagent's own tooling are deliberately
    generic: use the Session, checkpoint, restore and fork operations your kagent release offers (UI, CLI or API).
    **The work is not done until part B has passed.**

You need: a kagent 1.0 cluster with Substrate, a WorkerPool and a snapshot location; a container registry the cluster
can pull from; for part B also an orchestrator-core you can reach, a language model endpoint and a real person's access
token for Core.

## A. First check: the gate

The gate is a small app in the same image, `orchestrator_agent.substrate.gate:app`. It speaks the same contract as the
agent, so kagent treats it as a BYO runtime, but it does nothing else: each message is appended to
`/data/gate/log.txt`, and the task completes with the number of lines in that file. It records the **names** of the
request headers it receives (never their values, except whether `authorization` holds a bearer, the `x-user-id`, and
the bearer's unverified `iss`, `aud` and `azp` claims; never the token itself), and whether a TCP connection to each
host in `GATE_PROBE_HOSTS` opens.

### Build and push the gate image

1. From this branch, build the image with the `substrate` extra, and push it:

    ```shell
    docker build --build-arg UV_EXTRA_ARGS="--extra substrate" -t <registry>/orchestrator-agent-gate:dev .
    docker push <registry>/orchestrator-agent-gate:dev
    ```

2. Note the digest of the pushed image (`docker push` prints it, or
   `docker buildx imagetools inspect <registry>/orchestrator-agent-gate:dev`). You need it as
   `<registry>/orchestrator-agent-gate@sha256:<64 hex>`.

### Apply a gate Harness

3. Apply the Harness of `deploy/kagent/harness.yaml` with these changes: a name of its own (for example
   `orchestrator-agent-gate`), your digest as `workload.image`, your worker pool and snapshot location, and

    ```yaml
    spec:
      workload:
        image: <registry>/orchestrator-agent-gate@sha256:<64 hex>
        command: ["uvicorn", "orchestrator_agent.substrate.gate:app", "--host", "0.0.0.0", "--port", "8080"]
      env:
        - name: AGENT_MODE
          value: substrate
        - name: GATE_PROBE_HOSTS
          value: <core-host:port>,<llm-host:port>
    ```

    The gate needs no `WFO_CORE_MCP_URL` and no model, and no `DATABASE_URI`. Apply an Agent that selects it with
    `harnessRef.name`, as in `deploy/kagent/agent.example.yaml`.

### Try it

4. Create a Session on that Agent and send a message, for example `hello`. The task should complete with
   `log.txt has 4 lines` with two probed hosts: one line for the message, one for the headers and one for each probed host.
5. Send `sleep 120`. The gate records the message and holds the turn open for 120 seconds, so you can try the next
   two steps while it runs.
6. While the turn sleeps, send a second message to the same Session.
7. While the turn sleeps, delete the pod that hosts the Actor.
8. Create a checkpoint, send another message, restore the checkpoint, and send a message again. Fork the Session
   from the checkpoint and send a message to the fork.

### Record the answers

Fill in `docs/superpowers/specs/2026-12-10-kagent-harness-gate-results.md`: the date, the cluster and kagent version,
the gate image digest and who ran it, then these six questions. If an answer contradicts the design (no `/data`, no
carrier for the person's token, the gateway rejects the runtime), stop and revise the design before going on.

| # | Question | Where you see it |
| --- | --- | --- |
| 1 | Did the Session start and answer a message: did the gateway accept the runtime, and is the task COMPLETED in kagent? | Step 4 |
| 2 | Is `/data` mounted (the log has lines that survive between messages)? Does a checkpoint restore bring back the log as of the checkpoint, and a fork the parent's log up to the checkpoint? | The line count in the reply, steps 4 and 8 |
| 3 | Which header names reach the runtime, does `authorization` hold a bearer, and what is `x-user-id`? Confirm the issuer (`iss`) is the person's OIDC provider: a bearer the gateway or router stamps with its own (kagent) issuer is a platform credential, not the person's token, and must not be taken for the carrier. This is the person-token question. | The `headers:` line of `/data/gate/log.txt` on the Actor (see below) |
| 4 | Which of Core, the LLM endpoint and Postgres can the Actor reach, and how does a BYO Actor get an LLM key (the `kagent-credential-injected` placeholder from a `ModelConfig`, or something else)? | The `probe` lines of `log.txt`, also in the pod's log; add Postgres to `GATE_PROBE_HOSTS` to learn it |
| 5 | When the pod is deleted mid-turn: is the turn refused or aborted with the resend message, and does a second SIGTERM end the process under uvicorn? | Step 7 |
| 6 | Does a concurrent second send get the busy refusal (`session already has active work`)? | Step 6 |

The gate writes the headers and the probe results to `/data/gate/log.txt`, and only the line count comes back in the
reply, so you need a way to read that file on the Actor (a shell into it, or a mounted snapshot). If your cluster
offers none, say so in the results: question 3 then cannot be answered with this gate. The pod's log shows the probes
and the line count, but not the headers.

Finish the file with the decision: continue, or revise the design. The lines a message adds to the log read like:

```text
message: hello
headers: ['authorization', 'content-type', 'x-kagent-dispatch-id', ...] bearer=True x-user-id='alice' iss='https://idp.example/realms/surf' aud='orchestrator' azp='librechat'
probe core.example:8080: ok
```

Where the gate shows that no header carries the person's token, the agent can still read it from the message
metadata (`auth_token`) when the caller sends it there; with neither, every Core call fails closed, and that is a
decision to bring back to the owner of the design before part B.

## B. The acceptance run

Run this with the real agent. Use the Harness built from `deploy/kagent/harness.yaml` with the digest of the `substrate`
image from CI, filled in with what part A found out (credentials, egress, the person's token), and the Agent from
`deploy/kagent/agent.example.yaml`. Use a **real person's token**: Core has to see that person.

Each step names what you should observe. Write down what you saw, including when it differs.

1. **Create a Session** on the Agent. *Observe:* the Session is created and its Actor starts; the agent's log
   shows `substrate runtime serving` with the bootstrap revision and the gRPC and readiness ports.
2. **Send a turn that makes a Core call as that person**, with their token delivered the way part A found out, for
   example *How many active subscriptions are there?* *Observe:* a COMPLETED task with the count. In Core's request log
   (or audit trail) the call carries **that person's identity**, not a service account. Send the same turn with no
   token: the task FAILS with `No person's token reached the agent; Core is not called as the service.` and Core
   sees no request from the agent for it.
3. **Create a checkpoint** (call it `C1`). *Observe:* the checkpoint is created at the settled boundary of the turn.
4. **Send another turn** that adds something to the conversation, for example *Show five subscriptions of product
   `<a product name>`.* *Observe:* a COMPLETED task about that product.
5. **Restore checkpoint `C1`.** Then ask *What was the last thing I asked you to search for?* *Observe:* the agent's
   memory is that of `C1`: it refers to the count of active subscriptions and **not** to the product search of step 4.
   The answer is the evidence; if you can read `/data/orchestrator-agent/conversations/` on the Actor, the file
   matches `C1`, not step 4.
6. **Fork the Session from `C1`**, and ask the fork the same question. *Observe:* the fork remembers the turn of step 2
   and not the one of step 4. Now send each of the two Sessions a different turn and ask again: *Observe:* each
   remembers only its own continuation, so the fork **diverges** after the checkpoint, and neither gains the other's
   memory.
7. **Send a concurrent turn.** Start a turn that takes a while (a broad search or an export), and send a second message
   to the same Session before it finishes. *Observe:* the second send is **refused** with `session already has active
   work` and no second task is created in kagent for it; the first turn completes normally. After it completes, the
   same message is accepted.
8. **Delete the pod mid-turn.** Start a turn, and delete the pod that hosts the Actor while it runs. *Observe:* from
   SIGTERM the agent refuses new sends with `KAGENT_RUNTIME_DRAINING` and lets the running turn finish; its log shows
   the drain. A turn that finishes within `KAGENT_DRAIN_TIMEOUT` (kagent's default is 1200 s) completes normally and the
   Session is then suspended and can be resumed. A turn still running at that timeout ends as FAILED with *The agent's
   worker shut down before this turn finished. Send the message again.*: send it again and it completes. If the
   process is killed before the drain ends, kagent reports the Actor crashed and the turn is lost; note that as a
   finding. (The agent's own task deadline of 540 s ends a turn before the default drain timeout, so the *send again*
   message needs a shorter `KAGENT_DRAIN_TIMEOUT`, or the gate's `sleep` message, to be seen.)
9. **A turn kagent never sees a settled end for (the SDK's own `failed` case only).** The real agent cannot be made to
   do this on purpose, so use the gate Harness of part A, on a Session of its own. This step covers only the case
   where the A2A SDK saved its own `failed`; the worse case, where no final state was ever saved and kagent keeps
   the task in progress (the guide describes both), cannot be provoked with the gate: if you ever see a Session that
   stays busy long after `KAGENT_IDLE_TIMEOUT`, that is it, so note it as a finding. Send `reject`: the gate answers with an event the A2A SDK refuses, so
   the SDK fails the task while the gate's run is still going, and the runtime stops that run and lets go of the turn.
   *Observe:* the send fails; kagent shows the task `failed` but not settled. Send another message at once: *Observe:*
   it is **refused as busy** (by kagent, not with the runtime's `session already has active work`). Wait for
   `KAGENT_IDLE_TIMEOUT` (5 minutes by default): *Observe:* the runtime's idle report is accepted, the task is
   published as `failed` and the Session is suspended; the next message wakes it and completes. Write down what kagent
   did at each point, how long the refusal lasted and the exact error, even when it matches; the guide's open decision
   (should the runtime settle a `failed` task itself) is taken on this observation. If kagent instead accepted the send
   at once, or kept refusing after the idle report, note that as a finding.

The acceptance run has **passed** when steps 2 and 5 to 8 give the observations above, and step 9 is recorded. Record the outcome, with the
date, the kagent version and the image digest, in
`docs/superpowers/specs/2026-12-10-kagent-harness-gate-results.md`.

## After the runs

1. Update `deploy/kagent/harness.yaml`, its header comments and [the guide](kagent-harness.md#what-is-not-known-yet)
   with what the cluster told you: credentials, the person-token carrier, egress and `/data`.
2. If the carrier of the person's token is not the `Authorization` header or the message metadata, change
   `person_token` in `src/orchestrator_agent/substrate/identity.py`; it is the one place that reads it.
3. Delete `src/orchestrator_agent/substrate/gate.py` once the gate results are recorded.
