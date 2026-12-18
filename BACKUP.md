# TIAGo grasp training archive

Source files at the root match the code at run start. The snapshots directory mirrors project-relative paths so the archive can be checked out without overwriting local training data. The live backup follows run 810208 only. Earlier procedural runs, the mixed warm start, the wrist path and the controller investigation are retained for comparison.

For recovery, use a separate checkout with the same local dataset, generated robot and Isaac installation. Copy the contents of snapshots into that checkout before creating the training container. Keep the original seed 810208 and 36,000 attempts. The trainer restores the policy, optimizer, RNG, curriculum, replay state and selection panel from recordings/procedural_rl_810208/latest.pt. The checkpoint is authoritative if a report was written during evaluation before the trainer could commit an update. The best checkpoints contain evaluation-selected policies.

No credentials, simulator cache, raw asset files or Docker environment are archived. The filtered progress log includes printed trial outcomes. Any unfinished in-memory optimizer step is lost on an abrupt stop.
