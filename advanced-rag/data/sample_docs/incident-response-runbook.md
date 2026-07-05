---
title: Incident Response Runbook
doc_type: runbook
department: platform-engineering
---

# Incident Response Runbook

Sev1 incidents are declared in the #incident-bridge channel by the on-call
engineer. The on-call rotation is managed in PagerDuty by Platform
Engineering. Declaring an incident automatically pages the incident commander
rotation and opens a video bridge.

The incident commander owns communication: status updates go out every 30
minutes to the status page, which is operated by the Support team. Customer
communications above Sev2 must be approved by the VP of Engineering before
publication.

Database failover for the primary PostgreSQL cluster is executed with the
`pg-failover` tool owned by the Data Infrastructure team. Failover requires
two operators: one to execute and one to verify replication lag is below five
seconds before cutover.

After resolution, a blameless post-mortem is due within five business days.
Post-mortems are stored in the Engineering wiki and reviewed at the weekly
operations review chaired by the Director of Platform Engineering.
