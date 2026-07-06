---
title: VPN Access Policy
doc_type: policy
department: it-security
---

# VPN Access Policy

All remote access to internal systems must go through the corporate VPN
operated by the IT Security team. The VPN service is Acme SecureTunnel, which
authenticates against Okta with mandatory hardware-key MFA.

Contractors receive VPN access only after their sponsoring manager files an
access request in ServiceDesk and the request is approved by IT Security.
Contractor VPN accounts expire automatically after 90 days and require
re-approval to renew.

Split tunnelling is disabled by default. Exceptions require a written risk
acceptance signed by the CISO. Personal devices are not permitted on the VPN;
only hardware managed by Endpoint Engineering with an up-to-date compliance
posture may connect.

Access to the production network segment additionally requires membership in
the prod-operators group, which is owned by the Platform Engineering team and
reviewed quarterly.
