# [ICLR 2027] RACE: Refresh-Anchored Cache for Diffusion Acceleration

 [![Paper PDF](https://img.shields.io/badge/Paper-PDF-B31B1B)](https://arxiv.org/pdf/2612.21869)
 
![alt text](assets/framework.jpg)

RACE accelerates diffusion inference through **State-Guided Velocity Extrapolation (SGVE)** and **Refresh-Anchored Integral Correction (RAIC)**. It is training-free and uses the original model weights. 

## News
- **[2026.12]** Our paper has been accepted to **ICLR 2027**! :tada::tada: 

## How it works

1. **Refresh:** use SeaCache's spectral criterion to decide when to evaluate the full transformer. The first and last steps always refresh.
2. **Extrapolate:** on reuse steps, project the current latent state onto the secant between the two most recent refresh states, then transfer that coefficient to their raw model outputs. With only one observation, reuse its output.
3. **Correct:** at the next refresh, compare the true output with the extrapolated output. Use this endpoint residual and the actual sampling step sizes to estimate and correct the displacement accumulated during the interval.

## Quik Start

Install the dependencies for the selected model and follow its README; separate environments are recommended because the upstream projects have different requirements.

| Model | Tasks | Setup and commands |
| --- | --- | --- |
| FLUX.1-dev | Text to image | [FLUX](FLUX/README.md) |
| HunyuanVideo | Text to video | [HunyuanVideo](HunyuanVideo/README.md) |
| Wan2.1 | Text to video, text to image, image to video | [Wan2.1](Wan2.1/README.md) |
| MiniMax-H3 | Text to audio-video, first/last-frame and reference conditioning | [MiniMax-H3](MiniMax-H3/README.md) |

## Code layout

```text
race/
  attention.py          B200-compatible video attention backends
  core.py               Two-point prediction and interval correction
  spectral.py           Spectral refresh criterion
FLUX/
  race_forward.py       Diffusers transformer adapter
  race_generate.py      Image generation
HunyuanVideo/
  race_forward.py       HunyuanVideo transformer adapter
  race_generate.py      Video generation
Wan2.1/
  race_forward.py       Wan transformer adapter and guidance histories
  race_pipeline.py      Sampling with post-update correction
  race_generate.py      Image/video generation
MiniMax-H3/
  race_forward.py       Joint video/audio transformer adapter
  race_pipeline.py      Separate post-update video/audio corrections
  race_generate.py      Single audio-video generation
```

The adapters bind to individual model instances. The shared core is independent of the model and sampler; the model adapters handle the placement of the correction.

## Acknowledgments

This implementation builds on [SeaCache](https://github.com/jiwoogit/SeaCache), including its spectral refresh criterion, and the model implementations from [Diffusers](https://github.com/huggingface/diffusers), [FLUX](https://github.com/black-forest-labs/flux), [HunyuanVideo](https://github.com/Tencent-Hunyuan/HunyuanVideo), [Wan2.1](https://github.com/Wan-Video/Wan2.1), and [MiniMax-H3](https://github.com/MiniMax-AI/MiniMax-H3). Please follow the upstream code and model license terms.

## Citation

```bibtex
@misc{he2026racerefreshanchoredcachediffusion,
      title={RACE: Refresh-Anchored Cache for Diffusion Acceleration}, 
      author={Yu He and Haoyang Tong and Fang Li and Lichen Ma and Luohang Liu and Jingling Fu and Zhen Chen and Jinbao Xue and Ke Zhang and Junshi Huang},
      year={2026},
      eprint={2612.21869},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.21869}, 
}
```
