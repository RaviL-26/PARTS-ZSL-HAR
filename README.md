# PARTS Core Implementation

This repository contains the core Python implementation of **PARTS: Learning Part Semantics through Prototype Guidance for Zero-Shot Inertial Human Activity Recognition**.

## Contents

- `parts.py` — the core PARTS model implementation, extracted from the original project at `models/parts/parts.py`.
- `LICENSE` — MIT License for the original PARTS code in this repository.

## Scope

This is a source-code release of the core model file only. Supporting project modules, training and evaluation scripts, datasets, pretrained weights, and third-party source code are intentionally not included.

## Dependencies and integration

`parts.py` is **not standalone**. It depends on PyTorch and supporting modules from the full PARTS project, including:

- `models.common.imu_encoders`
- `models.registry`
- `utils.channel`
- `utils.body_part_grounding`
- `models.parts.components` (`Projector` and `TextEncoder`)

The `TextEncoder` integration in the full project uses ImageBind. ImageBind source code and pretrained weights are not included in this repository and remain subject to their own terms and license. Users must obtain and use those components separately in accordance with the upstream terms.

This repository does not include datasets or model checkpoints. Dataset access and use remain subject to each dataset provider's terms.

## Use

To integrate this file into a complete copy of the PARTS project, place it at:

```text
models/parts/parts.py
```

and provide the supporting modules listed above. The exact configuration and runtime environment must be taken from the corresponding full project release; they are not specified by this single-file source package.

## License

The original PARTS source file included here is distributed under the MIT License. See `LICENSE` for the complete terms. This license does not grant rights to separately obtained third-party components, model weights, or datasets.
