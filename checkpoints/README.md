# Pretrained models

Download both FFHQ-256 score models from the
[v1.0.1 release](https://github.com/chang-cai/STMP/releases/tag/v1.0.1).
From the repository root:

```bash
curl -fL --retry 3 -o checkpoints/score_first.pth \
  https://github.com/chang-cai/STMP/releases/download/v1.0.1/score_first.pth
curl -fL --retry 3 -o checkpoints/score_second.pth \
  https://github.com/chang-cai/STMP/releases/download/v1.0.1/score_second.pth
```

`score_first.pth` and `score_second.pth` are the first- and second-order score
models. To use different locations, pass `--first-checkpoint` and
`--second-checkpoint` to either demo.

## File sizes and SHA-256

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `score_first.pth` | 262,503,436 | `8c59ece2eca00ec36b63df74e67bbddc0dd1a21da64c8c48628de55886492224` |
| `score_second.pth` | 262,544,984 | `5698b876e05c0693a9f4789abfec322618aa14ae0b0fb73bb93975325aaf0708` |
