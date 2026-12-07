# cjk-resource-analysis
Code for analyzing Chinese, Japanese, and Korean language resources across arXiv and Hugging Face.

- [`hf_model_metadata/`](hf_model_metadata/) — Hugging Face model metadata scraping, with the collected data (14,226 model repositories, 2023-01-01 through 2026-03-31).
- [`arxiv_paper/`](arxiv_paper/) — merges the per-subject arXiv files and removes cross-listed duplicates. The arXiv paper data (296,688 papers, 2023-01-01 through 2026-03-31) is hosted on Hugging Face: [`CJK-dataset/CJK-dataset`](https://huggingface.co/datasets/CJK-dataset/CJK-dataset).

## Citation

The paper will appear at PACLIC 2026. This entry will be updated when the preprint and the proceedings information are available.

```bibtex
@inproceedings{choi2026cjk,
  title     = {CJK Representation across arXiv Papers, Hugging Face Datasets, and Models},
  author    = {Choi, Dasol and Lee, DongGeon and Yoon, Dokyoon and Song, Youngsook},
  booktitle = {Proceedings of PACLIC 2026},
  year      = {2026},
  note      = {To appear}
}
```
