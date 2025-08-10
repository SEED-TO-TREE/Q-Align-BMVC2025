
# Q-Align: Alleviating Attention Leakage in Zero-Shot Appearance Transfer via Query-Query Alignment
> Official implementation of Q-Align (BMVC 2025) – A method to mitigate attention leakage in zero-shot appearance transfer.

Accepted at **BMVC 2025** 🎉  
[Paper PDF](link_to_paper) | [Supplementary PDF](link_to_supplementary) 

---


## Highlights
- Introduces **Query-Query Alignment (Q-Align)** to alleviate *attention leakage* in zero-shot appearance transfer.
- Built on Stable Diffusion; improves both **structural consistency** and **appearance fidelity** compared to prior methods.
- Shows clear improvements in both qualitative and quantitative experiments.

---

## Visual Examples

![Q-Align vs Cross-Image](docs/qualitative_comparison.png)

---


## Environment Setup

You can set up the environment using either `conda` or `pip`.

**Using Conda (recommended)**:
```bash
conda env create -f environment/environment.yaml
conda activate qalign
````

**Using Pip**:

```bash
pip install -r requirements.txt
```

---

## How to Run

To reproduce the results described in the paper (both Q-Align and Cross-Image outputs will be saved):

```bash
python run_qalign_crossimage.py \
    --app_image_path image_inputs/bird_in_style.png \
    --struct_image_path image_inputs/bird_in_struct.png \
    --output_path outputs \
    --domain_name bird \
    --contrast_strength 1.67 \
    --swap_guidance_scale 3.5
```

### Arguments:

* `--app_image_path`: Path to the appearance image.
* `--struct_image_path`: Path to the structure image.
* `--output_path`: Directory where results will be saved.
* `--domain_name`: Domain of the input images (e.g., `bird`).
* `--contrast_strength`: Controls the contrast strength for attention contrasting.
* `--swap_guidance_scale`: Adjusts the guidance scale for appearance guidance.

Outputs will be saved in the specified `outputs` directory.

---

## Acknowledgments

This repository builds upon the official [Cross-Image implementation](https://arxiv.org/abs/2311.03335).

---

## Citation

```bibtex
@inproceedings{kim2025qalign,
  title={Q-Align: Alleviating Attention Leakage in Zero-Shot Appearance Transfer via Query-Query Alignment},
  author={Kim, Namu and Kweon, Wobin and Kim, Minsoo and Yu, Hwanjo},
  booktitle={BMVC},
  year={2025}
}
```

---

## License

This project is licensed under the [MIT License](LICENSE).

