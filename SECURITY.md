# Security policy

## Reporting a vulnerability

Please report security problems privately, not in a public issue:
use the **Report a vulnerability** button on this repository's
**Security** tab. You will get a reply within 14 days.

Please include the file and line, the steps to reproduce,
and what an attacker could do with it.

## Scope

- The Workbench (`workbench.py`) is a local tool. It listens on
  `127.0.0.1` only and is not designed to be exposed to a network.
  Running it on a public address is outside this policy.
- The project calls local model servers (Ollama, LM Studio) and stores
  no credentials. Never commit a `.env` file or API keys.
- Third-party code and data (OSMnx, OR-Tools, Leaflet, OpenStreetMap,
  LaDe) are covered by their own projects; please report problems there.

## Supported versions

Only the latest release receives fixes.
