# PACT: Pruning and Clustering-Based Token Reduction for Faster Visual Language Models, CVPR 2025

[![arXiv](https://img.shields.io/badge/arXiv-2504.08966-b31b1b.svg)](https://arxiv.org/abs/2504.08966)[![CVPR 2025](https://img.shields.io/badge/CVPR-2025-blue.svg)](https://openaccess.thecvf.com/content/CVPR2025/html/Dhouib_PACT_Pruning_and_Clustering-Based_Token_Reduction_for_Faster_Visual_Language_CVPR_2025_paper.html)

PACT is a training-free visual token reduction method for efficient inference in vision-language models (VLMs). It combines visual token pruning and clustering-based token merging. Token reduction is independent of the textual context and does not require explicit attention scores for token selection, making it suitable for multi-turn conversations.

**Keywords:** Vision-Language Models (VLMs); Multimodal Large Language Models (MLLMs); inference-time visual token reduction; token reduction; visual token compression; visual token pruning; token clustering and token merging; training-free visual token reduction; efficient VLM inference; FlashAttention-compatible token reduction; positional-bias mitigation in token pruning.


## PACT Performance

We evaluate PACT on LLaVA-OneVision-7B, Qwen2-VL-7B-Instruct, InternVL2-8B, and LLaVA-1.6-Mistral-7B. Across all four models, PACT achieves approximately 70% visual token reduction while retaining over 98% of the original performance on average across the evaluated benchmarks.

On LLaVA-OneVision-7B, PACT achieves a 50% token reduction with negligible performance loss and a 71.3% reduction with only a 1.4% relative performance drop.

<table>
  <tr>
    <td><img src="docs/Average_Metric_Ratio_vs_Reduction_Ratio_base.png" alt="PACT Performance LLAVA" width="97%"></td>
    <td><img src="docs/Average_Metric_Ratio_vs_Reduction_Ratio_base_qwen.png" alt="PACT Performance Qwen" width="100%"></td>
  </tr>
  <tr>
    <td align="center"><span style="font-size:10px">PACT vs other methods on LLaVA-OneVision-7B</span></td>
    <td align="center"><span style="font-size:10px">PACT vs other methods on Qwen2-VL-7B</span></td>
  </tr>
  <tr>
    <td><img src="docs/Average_Metric_Ratio_vs_Reduction_Ratio_clustering.png" alt="DBDPC Performance LLAVA" width="97%"></td>
    <td><img src="docs/Lavanext_Reduction_Ratio_base.png" alt="PACT Performance LLaVA-NeXT" width="100%"></td>
  </tr>
  <tr>
    <td align="center"><span style="font-size:10px">DBDPC vs other clustering algorithms on LLaVA-OneVision-7B</span></td>
    <td align="center"><span style="font-size:10px">PACT vs other methods on LLaVA-1.6-Mistral-7B</span></td>
  </tr>
</table>

## Setup

```bash
conda env create -f environment.yml
conda activate pactenv
pip install flash-attn==2.6.3
```

## Usage

### 1. Testing Existing Methods

Our repo allows you to test **PACT** along with different visual token reduction methods like **FastV**, **Visual Token Withdrawal**, **ToMe**, and four clustering algorithms: agglomerative clustering, k-means, Density Peaks Clustering, and DBSCAN.

You can find scripts in the `scripts` folder to reproduce results from the paper. 
For example, to test PACT on LLaVA-OneVision-7B, you can run:

```bash
cd PACT/scripts
bash pact_llava-onevision7b.sh
```
[This script file](scripts/test_different_methods_llava-onevision7b.sh) demonstrates how to test all the different methods supported by our repository. Each method is defined by a config file, with different config files available in the [configs folder](configs/).
For documentation on config file parameters, refer to this [file](docs/CONFIGDOC.md).

### 2. Testing Custom Reduction Methods

You can also test a custom pruning or clustering-based reduction method or combine both by using:
- [custom_clustering.json](configs/custom_clustering.json) for custom clustering-based methods.
- [custom_pruning.json](configs/custom_pruning.json) for custom pruning methods
- [custom_combined.json](configs/custom_combined.json) for combining both pruning and clustering-based merging.

In addition to using the correct config file, you need to implement your reduction logic by modifying the `custom_pruning` function (which computes scores for token pruning) and/or the `custom_token_reduction` function (which typically defines a clustering-then-merging method) in [utils.py](transformers/PACT/utils.py). Please refer to the documentation of these functions for more details. Once implemented, you can easily test your custom pruning methods, your custom clustering-based reduction methods, or even combine both by running:

```bash
cd PACT/scripts
bash test_custom.sh
```

## Implementation Details

The visual token reduction is implemented by modifying [`llava_arch.py`](LLaVA-NeXT/llava/model/llava_arch.py) and [`modeling_qwen2.py`](transformers/models/qwen2/modeling_qwen2.py) for LLaVA-OneVision, and [`modeling_qwen2_vl.py`](transformers/models/qwen2_vl/modeling_qwen2_vl.py) for Qwen-VL 2.0. The modifications are based on functions defined in [`utils.py`](transformers/PACT/utils.py).


## Citation

If you find our work useful, please consider citing our paper:

```bibtex
@InProceedings{Dhouib_2025_CVPR,
    author    = {Dhouib, Mohamed and Buscaldi, Davide and Vanier, Sonia and Shabou, Aymen},
    title     = {PACT: Pruning and Clustering-Based Token Reduction for Faster Visual Language Models},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2025},
    pages     = {14582-14592},
    doi       = {10.1109/CVPR52734.2025.01359}
}
```

## Acknowledgments

This work received financial support from Crédit Agricole S.A. through the research chair with Ecole Polytechnique on Trustworthy and Responsible AI. 
