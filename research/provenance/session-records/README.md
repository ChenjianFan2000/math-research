# Archived timing and execution evidence

Each session directory preserves its completed timing journal, summary, and
full command outputs. `manifest.json` maps the original operational paths to
archived files and records SHA-256 hashes. Older notes that mention
`research/logs/NAME...` can be resolved through these manifests after cloning.

From the repository root, run `./tools/finish-turn.py NAME` to archive a completed notebook session.
Run `./tools/archive-session.py --verify NAME` to check the stored evidence after cloning. Commit
reports referenced by `canonical_path` under `research/results/` together with the session
directory. The verifier reads both locations and lists declared omissions. Standalone session and
retry commands are in the [archive
instructions](../../../COMPUTATION_RULES.md#timing-export-and-evidence-archival).
