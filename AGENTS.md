先读 [README](README.md)。1,000 对复测用 `python -B -m experiments.paired21.audit_panel`，论文主表用 `python -B -m experiments.assessment`。比较时说明工作点、分母与证据范围。

- Never run model inference or download weights locally.
- Only access authorized research directories on the server. Never stop other users' GPU processes.
- Use published baselines only; do not create custom attacks.
