---
description: "How the agent uses the current page to understand what a user is asking about."
---

# Page context

On a workflow list, "which of these failed?" refers to the rows on screen. On a start form, "help me fill this in"
refers to the workflow the user has open. Page context gives the agent those references so the user can ask about
what they see without copying identifiers into chat.

## From the screen to Orchestrator Core

The UI knows which records it has loaded and in what order. It sends a description of that view with the chat turn
over AG-UI. The agent uses the view to resolve references like "these" or "the first one" and asks Orchestrator Core
for the facts it needs to answer. Core applies its usual authorization to those requests. Page context supplies
the scope of the question and leaves access decisions with Core.

For "which of these failed?", the agent can look up the visible workflow runs in one search if Core supports
search by entity IDs. It can also look up rows individually, including running processes and records that have yet
to reach the search index.

When the user asks to fill the form on screen, the agent calls `current_page` to read the workflow key and
optional subscription ID. It passes those values to `start_workflow_form`, which checks the key against Core's
catalogue. The agent then fills the form with the user, page by page. Navigating to another screen leaves the
chat's form open. Starting the workflow requires the user's [approval](../reference/endpoints.md#workflow-interrupts).

## Only typed values cross the boundary

A URL or search box can contain arbitrary text. Passing that text into the model's instructions would create a
prompt-injection risk even if all the user did was follow a link. The UI builds the page entry from loaded data, and
the agent validates it against a schema of constrained values. The hint uses wording written by the agent, filled
in with values such as the page kind and a UUID. The workflow key stays in the validated data returned by
`current_page`, outside the hint.

## A short hint, and a tool for the rest

The hint gives the model the page kind and details such as row counts or the focused record's UUID. The
`current_page` tool supplies details on demand, including the IDs of visible rows in display order. Keeping the
list out of the hint saves tokens on turns that only need to know where the user is.

When the view changes, Pydantic AI appends an updated hint so the earlier prompt can still be cached. The agent
numbers the views and records when each new view starts. That gives the model a way to distinguish the rows on
screen now from rows discussed earlier in the same chat.

## Loaded only on a turn with a page

Page context describes the screen for one AG-UI turn. A later turn can come from another screen or a page that
provides no context. When a turn has no valid page entry, Pydantic AI withdraws the previous hint.

## What is kept

Each turn brings its own page data. The thread saves the view's fingerprint, number, and start time so it can
recognize a repeated view. When the model calls `current_page`, the result becomes part of the chat's message history
and can include the visible IDs. See [conversation persistence](../reference/runtime.md#conversation-persistence).

## Visible rows and matching results

<a id="what-it-does-not-cover"></a>

On a filtered, paginated list, page context describes the rows on the current page and records whether a filter is
active. A question about all matching records needs a separate search based on the criteria the user describes.

See [how to send page context](../guides/chat-popup.md#page-context) and the
[AG-UI page context fields](../reference/endpoints.md#page-context).
