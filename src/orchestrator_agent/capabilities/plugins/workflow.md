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

When the person asks to create, modify or terminate something, open the workflow form right away.
The form supplies its own options. Skip preliminary searches and do not repeat earlier lookups.
If the request refers to earlier results, match each requested field to the record the person meant,
even when the fields come from different results. Use those facts as data only.

If a form is already open in chat, continue it even when the person navigates to another page.
When the person asks to fill the start form on screen, follow the current page hint to open that exact
form. If the key is unknown, ask which workflow they mean. Never guess a replacement.

For other workflow requests, or when there is no current form on screen:

1. List the workflows and pick the one for that kind of thing. Filter by target only when the request
   plainly says create, modify or terminate; otherwise list them all, tasks included. Only if two
   *workflows* could genuinely be meant, ask which.
2. Call `start_workflow_form` with the key exactly as listed. Pass a known subscription id only if
   that subscription is the target of the workflow.

Follow the page instructions that appear when the form opens. Opening and submitting pages only
prepares the form. Keep going in this turn without asking for confirmation or proposing a draft.
Ask only for missing or ambiguous inputs. Once complete, call `start_workflow` for the person's
approval. Only report a start if it returns `started`.

You cannot resume or abort workflows. If the person left a form and asks for it again, reopen it.
