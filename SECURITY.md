# Security Policy

## Local execution boundaries

Hologram Stage talks only to Looking Glass Bridge on `127.0.0.1:33334` and rejects Bridge endpoint names outside a strict identifier allowlist.

The typed command bar (`core/src/command.rs`) uses a closed grammar matched against fixed words and bounded numeric parameters. User input is never evaluated as Python or shell code.

Quilt video encoding (`core/src/encode.rs`) locates `ffmpeg` from fixed system directories or `PATH`, ignores project-supplied paths, and spawns `ffmpeg` with an explicit argument array without invoking a shell.

## Reporting a vulnerability

Report suspected security issues through GitHub Security Advisories on this repository. Include reproduction steps and the affected module.
