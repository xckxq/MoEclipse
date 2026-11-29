# MoEclipse: Privacy-Preserving Personalized MoE Inference in Cloud–Edge–Device Systems

MoEclipse runs LoRA-personalized mixture-of-experts inference across cloud, edge and device. The device initializes the input, while cloud and edge compute on secret shares. APC-Linear combines public base-model projections with edge-held LoRA factors. Routing-aware sparse protected execution (RSPE) evaluates the selected experts.

![MoEclipse architecture showing offline preprocessing, input initialization, APC-Linear, routing-aware sparse protected execution and decoder state continuation](docs/assets/overview_f.png)

## Quick Demo

The CPU demo runs all 16 OLMoE decoder layers and the 50,304-token readout for the fixed public prompt `The capital of France is`. The isolated release validation returned **Paris** (token **7785**), matching ground truth and the independent FP32 reference. Use the replay material only for this public benchmark.

![Rich terminal capture from the isolated Quick Demo, showing Paris, token 7785, and 82.66 seconds of online inference](docs/assets/quick-demo.png)

<sub>Rendered by the original Rich interface from the isolated run’s saved log and result.</sub>

## Reproduce

Use Ubuntu 24.04 x86-64 with Python 3.12. Download the v1.0.0 assets with a GitHub CLI session that has access to the private repository. The bootstrap checks the required assets against the release manifest and configures the bundled runtime. [GitHub Releases](https://github.com/xckxq/MoEclipse/releases)

```sh
assets=./moeclipse-assets
gh release download v1.0.0 -R xckxq/MoEclipse -D "$assets" --skip-existing
python3 -B "$assets/reproduce.py" quick --release "$assets"
```

Full Reproduction uses an RTX 4090 on WSL 2 to generate one-use material. Reuse the same installation and stock for both phases.

```sh
python3 -B "$assets/reproduce.py" full --release "$assets" --phase prepare
python3 -B "$assets/reproduce.py" full --release "$assets" --phase run
```

Preparation, stock reuse, the Run loader and the corrected readout components passed their respective checks. The historical integrated run failed at final RMSNorm. An integrated run with the corrected readout remains unverified.

## Documentation

- [Installation and host requirements](docs/installation.md)
- [Release assets, mode-specific downloads and disk budgets](docs/prebuilt-resources.md)
- [Quickstart and source entry points](docs/quickstart.md)
- [Configuration](docs/configuration.md)
- [Validation results and timings](docs/validation.md)

MoEclipse source code is [MIT licensed](LICENSE). Third-party code, dependencies and model resources retain their [respective licenses and notices](licenses/).
