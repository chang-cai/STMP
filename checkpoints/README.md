# Pretrained score models

Two pretrained FFHQ-256 models are required. Download them from the
[v1.0.0 release](https://github.com/chang-cai/STMP/releases/tag/v1.0.0).
Model weights are separate from Git history and are not downloaded automatically.

From the repository root:

```bash
curl -fL --retry 3 -o checkpoints/score_first.pth \
  https://github.com/chang-cai/STMP/releases/download/v1.0.0/score_first.pth
curl -fL --retry 3 -o checkpoints/score_second.pth \
  https://github.com/chang-cai/STMP/releases/download/v1.0.0/score_second.pth
```

Place the first-order model at `checkpoints/score_first.pth` and the second-order
model at `checkpoints/score_second.pth`, or pass `--first-checkpoint` and
`--second-checkpoint`. Environment variables `STMP_FIRST_CHECKPOINT` and
`STMP_SECOND_CHECKPOINT` can also provide the paths.

The historical training filenames are `first_order_dir/checkpoint_48.pth` and
`results/checkpoints/checkpoint_24.pth`, respectively. The release copies contain
only their `model` tensor dictionaries, with optimizer/training metadata removed.
Every exported tensor was checked for exact equality with the original weights.
All learned keys are loaded strictly after removing the DataParallel `module.`
prefix. The deterministic `sigmas` buffer is reconstructed if absent.
The release assets contain these tensor-only files. Checkpoint files are
excluded from Git by `.gitignore`.

## File sizes and SHA-256

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `score_first.pth` | 262,503,436 | `8c59ece2eca00ec36b63df74e67bbddc0dd1a21da64c8c48628de55886492224` |
| `score_second.pth` | 262,544,984 | `5698b876e05c0693a9f4789abfec322618aa14ae0b0fb73bb93975325aaf0708` |
