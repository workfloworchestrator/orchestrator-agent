---
description: "How the agent learns which WFO UI page the user is on, what crosses each part of the stack, and why only typed values do."
---

# Page context

With page context, the agent knows which page of the WFO UI the user is looking at. A question like "which of these
failed?" on the workflows list, or "help me fill this in" on a start form, then works without the user copying IDs
into the chat. This page explains how the page travels from the UI through the agent to Orchestrator Core, and why
it is built this way.

To turn page context off in the UI, or to publish it from a page of your own, see
[Agent page context](https://workfloworchestrator.org/orchestrator-ui-library/guides/agent-page-context/) in the UI
library docs. The exact format is listed in [Endpoints: page context](../reference/endpoints.md#page-context). To
send it from a portal of your own, see [Send the page to the agent](../guides/chat-popup.md#page-context).

## From the screen to Orchestrator Core

A question asked with page context passes through four parts of the stack. Each part adds only what it owns:

1. **The UI page publishes what it shows.** Each list, detail page and start form of the WFO UI reports what it
   has loaded: the page kind, the tab, the IDs of the rows on screen in display order, the paging, whether a search
   filter is applied and, on a start form, the workflow and subscription. The values come from data the page loaded,
   not from the URL.
2. **The chat sends it with every message.** The UI turns the page into one AG-UI `context` entry with the
   description `wfo_page` and a JSON value. The chat popup, `WfoChat` from
   `@orchestrator-ui/orchestrator-agent-chat`, sends that entry with every message to `POST /agui/`. When the UI
   finds anything invalid in the page, it sends no entry at all.
3. **The agent validates it and tells the model.** The agent checks the entry again against a strict schema. A valid
   page adds the page-context capability to this turn's run. The model gets a short hint, about 30 tokens: the page
   kind, the tab and counts, and on a detail page the one UUID it is about. When the question needs the rows on
   screen, the model calls the `current_page` tool for the full page.
4. **Orchestrator Core answers with the user's token.** The agent fetches what the question needs with the normal
   Core tools over MCP, with the user's own token:
    - several rows at once with `search`, passing `entity_type` and `entity_ids` (the visible IDs), plus filters
      for the question, such as status failed;
    - a single entity with the `get_*` tools, such as `get_subscription_domain_model` or `get_process_status`. These
      also cover entities too new to be in the search index, and running processes, which the index updates only
      when a process finishes;
    - on a start form, the form-fill skill, through `start_workflow_form` with no arguments. The agent then uses the
      workflow and subscription of the form on screen, after checking the workflow against Core's catalogue.

The answer streams back to the chat like any other answer.

Searching within `entity_ids` needs an Orchestrator Core whose `search` tool has that parameter. The agent mentions
it to the model only when Core's `search` tool offers it; otherwise the model uses the `get_*` tools for each row.

## Only typed values cross the boundary

The page entry carries only enums, UUIDs, integers, a boolean and a workflow key of lowercase letters, digits and
underscores. It never carries the URL, the query string, the search text, sort fields, labels, descriptions or what
the user typed in a form.

The reason is prompt injection. Anyone can put text in a link: a URL or a search term that reaches the model is an
instruction the attacker chose, delivered by a user who only clicked a link. Typed values cannot carry an
instruction. The design applies this rule three times:

- **The UI builds the entry from loaded data and validates it.** Anything out of shape, such as a non-UUID ID, an
  unknown key or too many IDs, sends no entry.
- **The agent validates it again and drops it whole.** An unknown key, a wrong type, more than 100 IDs per kind or
  200 in total, or a value over 12 KB drops the entire entry, not the bad field. The turn then runs as if no page was
  sent; the client gets no error.
- **The model reads only text the agent writes.** The hint is a sentence the agent writes, with enum labels, numbers
  and UUIDs filled in. Even the workflow key of an open start form stays out of the hint: the model gets it as data
  from `current_page`, and the handoff takes it from the validated page itself.

Page context says what the user looks at. It grants nothing: every fetch uses the user's token, so the agent can only
read what the user could already read in the UI.

## A short hint, and a tool for the rest

The IDs of the rows on screen are not in the hint. Fifteen to a hundred UUIDs in every prompt would cost tokens on
every turn, including turns that do not need them. They would also change the prompt with every page and so defeat
prompt caching. The hint says enough for the model to know where the user is; `current_page` returns the rest when a
question needs it.

The hint uses pydantic-ai's append mode for instructions. The first page of a thread stays in the cached start of the
prompt, and a later page is added as a short update instead of rewriting that start. Each new page also gets a view
number and the time it was first reported, such as "view 3 (since 10:42)". The view number keeps "these" tied to the
page on screen now, not to a list from earlier in the conversation.

## Loaded only on a turn with a page

The capability is not part of the agent. The AG-UI route adds it to a single run, and only when that turn carries a
valid `wfo_page` entry. A2A, the OpenAI-compatible `/v1` endpoint, LibreChat and MCP clients never send one, so they
never load it: no hint, no `current_page` tool.

A chat can move to a page that publishes nothing, or the UI can stop sending pages. The next turn then runs without
the capability. pydantic-ai still withdraws the earlier hint in that turn, so the model is not left with a stale page.

## What is kept

The page itself is not saved with the chat; each turn brings its own. The thread keeps only its view number. A
`current_page` result is a tool result like any other, so it stays in the chat's message history with the IDs it
returned, and is deleted with the chat. See [Conversation persistence](../reference/runtime.md#conversation-persistence).

## What it does not cover

- **Only the visible page.** `current_page` returns the rows on screen, not every result of the user's filter. The
  filter itself is never sent, only the fact that one is applied. A question about all matching rows needs the model
  to search for them itself.
- **Only typed pages.** The UI publishes the pages listed in its guide. A custom page publishes nothing until it
  calls `useWfoAgentPage`; until then the chat works as it would without page context.
