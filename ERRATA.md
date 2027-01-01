# Simulation example notes

Check `VERSION.txt` at the project root before comparing results. Keep the ZIP
that matches your book version. The following notes apply to this snapshot.

| Exercise | What you may see | What to do |
| --- | --- | --- |
| Chapter 7 training | The vision-language backbone stays frozen. | See Section 7.2.2 for the projection layers that can also change. |
| Chapters 7 and 8 training | The console says `Using Hub dataset` even for a local recording. | Verify the dataset ID, directory and episode count before training. |
| Chapter 9 training | The missing-data error suggests a command without `--locked`. | Follow Sections 9.2.5 and 9.2.6. Back up any earlier output before running augmentation. |
| Chapter 9 evaluation | A short run shows a smaller denominator. | Read `n_episodes` and the episode entries in `eval.json`. |
| Chapter 9 comparison | The Chapter 8 baseline stays fixed. Comparison requires five standard checkpoints, seed 42 and 20 episodes. | Compare your own evaluation files under the same conditions. |

Use the public example issue form for reproducible code problems. Keep
editorial questions and sensitive details out of public reports.
