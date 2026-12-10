---
id: relations
description: Which subscriptions use a subscription, and which ones it depends on, as a small table.
a2a_tags: [relations, dependencies, in_use_by, depends_on]
examples:
  - Which services use this port?
  - What depends on corelink abc123?
  - What does subscription abc123 run on top of?
defer_loading: false
tools: [SUBSCRIPTION_RELATIONS_TOOL]
---
# Subscription relations

A question about what uses a subscription, or what it uses, is answered from the relation graph alone:
"who uses this port", "which services depend on this corelink", "what runs over this subscription",
"what is this service built on". Do not fetch a domain model for it: that is the whole product-block tree
of the subscription, takes minutes and is not needed.

## How to act
- Get the full subscription id first when the user gave a name, description or id prefix (search or
  resolve the entity), then ask for its relations in the direction the question implies: what *uses* it
  (in_use_by) or what it *depends on* (depends_on). Ask for both when the question does not say.
- Several subscriptions: ask for each one's relations; never fetch their domain models to compare them.
- Terminated subscriptions are left out unless the user asks for the history.
- Answer from the table: the subscriptions found, with their customer, product and status. Each table is
  preceded by a counts line (for example "in_use_by: 9 subscriptions (4 active, 5 terminated)"): quote that
  line for the total and the number per status, and do not recount the rows yourself. When the list says it
  is cut off, say so and offer to narrow it.
- Only when the question is about values inside a subscription (a port's speed, a service's VLANs) is its
  domain model needed.
