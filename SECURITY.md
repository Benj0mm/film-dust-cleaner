# Security and privacy

Film Dust Cleaner is local-first:

- Images are processed in memory on the local machine.
- There is no upload, telemetry, account, or cloud API.
- The only network operation is the explicit `download_lama.py` run.
- Downloaded model weights are verified by size and SHA256 in the downloader.

## Reporting

For a security issue, avoid posting private scans or personal paths in a
public issue. Open a minimal report with the version, operating system, and
the steps that trigger the issue.

## Model downloads

If you mirror the model or bundle it with a distribution, verify the license
and checksum yourself. This repository does not ship `models/big-lama.pt`.
