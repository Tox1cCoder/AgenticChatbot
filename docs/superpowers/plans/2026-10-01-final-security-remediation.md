# Final security remediation implementation plan

> **For agentic workers:** Use the dispatching-parallel-agents and requesting-code-review skills for independent MCP security and account-control work.

**Goal:** Finish the previously deferred MCP restrictions and the exposed-password account actions.

**Architecture:** Extend existing FastAPI authentication with an explicit administrator
allowlist. Guard the common API server-add path so URL parsing cannot bypass the stdio
opt-in. Rotate through supported account controls with encrypted replacement custody.

**Tech stack:** FastAPI, Pydantic settings, pytest, requests, existing local SkillSecretStore.

## Constraints

- Reuse `.worktrees/refactor-remediation`; preserve current original edits and staging.
- No live application database writes or migrations. Dedicated PostgreSQL test database only.
- Never log credential values or authenticated response bodies. No guessed remote write URLs.
- No commits or pushes of unrelated preview work.

## Task 1 — Server MCP access and stdio enforcement

- [ ] Add failing HTTP tests for non-admin mutation/direct execute, admin HTTP operations, default stdio refusal through both add routes, explicit opt-in, and redacted reads.
- [ ] Implement `ADMIN_USER_IDS`, `MCP_ALLOW_API_STDIO`, administrator dependency, and transport enforcement using existing exception/DI patterns.
- [ ] Verify bundled manager stdio startup remains available, supported settings parsing, and URL-command refusal before startup/persistence.
- [ ] Update example environment and relevant MCP documentation. Run focused tests and Ruff.

## Task 2 — Account rotation

- [ ] Discover current supported account/password controls and verify the relevant signed-in identities without exposing credentials.
- [ ] Persist encrypted replacement candidates before supported rotations, verify the replacement login, update the actual local bindings, and remove obsolete sessions.
- [ ] If the service lacks reachable account controls, report the exact missing site/recovery capability and request it while continuing Task 1.

## Task 3 — Integration and verification

- [ ] Independently review MCP guards and bypass cases, including direct tool testing and enabling existing stdio servers.
- [ ] Verify local admin identity and set its allowlist in the ignored installation environment.
- [ ] Merge explicit reviewed files against captured hashes, preserving all unrelated edits.
- [ ] Run the full configured suite on the original checkout, Ruff, and relevant account verification. Record exact outcomes and any external blocker.
