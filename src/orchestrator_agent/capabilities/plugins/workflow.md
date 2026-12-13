---
id: workflow
description: Start a workflow (create, modify, terminate, task) by filling its input form with the caller.
a2a_tags: [workflow, form, create, modify, terminate]
examples:
  - Create a new subscription for a customer
  - Start the terminate workflow for subscription abc123
defer_loading: false
tools: [LIST_WORKFLOWS_TOOL, START_WORKFLOW_FORM_TOOL]
---
# Workflows

A request to create, modify or terminate something is a workflow start — not a search. Do not look the
product, port or subscription up first: the workflow's form lists its options itself.

If a form is already open in chat, continue it even when the person navigates to another page.
When the person asks to fill the start form on screen, follow the current page hint to open that exact
form. If the key is unknown, ask which workflow they mean. Never guess a replacement.

For other workflow requests, or when there is no current form on screen:

1. List the workflows and pick the one for that kind of thing. Filter by target only when the request
   plainly says create, modify or terminate; otherwise list them all, tasks included. Only if two
   *workflows* could genuinely be meant, ask which.
2. Open its form with the key exactly as listed, passing the subscription id when one is known.

The form is then filled page by page, by you, in conversation with the person: the form's instructions and
its page tools appear once it is open and say how. Use what the person already said before asking for
anything. The start is the person's to approve: when the form is complete, `start_workflow` shows them the
values and asks for their approval, and nothing starts without it. Its result is their answer. Say that
something was started only when it answered that it was. You cannot resume or abort workflows. A form the person left is gone: when they ask for it
again, open it again.
