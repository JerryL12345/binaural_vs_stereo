# Binaural vs. Stereo

**Which aspects of a mix change when listeners hear the same music in binaural and stereo versions?** This project predicts the direction and strength of preference for each perceptual attribute, using differences in acoustic features between matched mixes.

[AES paper 10321](https://aes.org/publications/elibrary-page/?id=23283) · [Training code](pairwise_differential_mlp.py) · [中文说明](#中文说明) · [MIT license](LICENSE)

## The listening study

The conference study compared 17 pairs of musical excerpts across eight genres. The 39 recruited listeners each evaluated a subset of the material. A listener could prefer either version or report a tie for each attribute.

| Attribute group | What listeners judged |
| --- | --- |
| Timbre | Brightness, fullness/thickness, clarity, spectral balance |
| Spatial impression | Localization precision, source width, source depth, envelopment/immersion, externalization |
| Reverberation | Reverberation quality, reverberation energy |

### Reading a preference score

For a given piece and attribute, a binaural preference contributes +1, a tie contributes 0 and a stereo preference contributes −1. For example, six binaural votes, two stereo votes and two ties give a mean preference of **+0.4**. A score of zero can mean that everyone tied or that opposing votes cancelled. Keep the vote counts when that distinction matters.

The acoustic input is the feature vector for the binaural mix minus the vector for the stereo mix. The model estimates a continuous preference difference for each attribute. Leave-one-pair-out evaluation keeps both versions of a piece together.

## From data to predictions

| Stage | Files | What to check |
| --- | --- | --- |
| Score judgments | [Chinese](process_three_point_scores.py) · [English](process_three_point_scores_en.py) | Pair order and the meaning of each result code |
| Extract acoustic features | [audio_features.py](audio_features.py) | Two-channel audio and matching sample IDs |
| Fit and evaluate | [main_pipeline.py](main_pipeline.py) · [pairwise_differential_mlp.py](pairwise_differential_mlp.py) · [perceptual_mlp.py](perceptual_mlp.py) | Pair membership, held-out pieces and feature selection |
| Inspect results | [visualization.py](visualization.py) · [baseline catalog](baseline_models_catalog.md) | Per-attribute errors and the rule for zero scores |

## Quick start

Use a Python virtual environment. Run the following from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python process_three_point_scores.py --help
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

### Prepare the data

Use one two-channel WAV file per mix. The pipeline sorts `*.wav` filenames lexicographically and takes the first `--sample-count` files. Use zero-padded names such as `00_binaural.wav`, `01_stereo.wav`, `02_binaural.wav` and `03_stereo.wav`. Even indices identify binaural mixes and the following odd indices identify their stereo partners.

The comparison CSV uses zero-based indices. A `win` favors `sample_i`, a `lose` favors `sample_j`, and a `tie` favors neither. Use the exact attribute names listed in [PERCEPTUAL_DIM_NAMES](perceptual_mlp.py).

```csv
dimension,sample_i,sample_j,result
Brightness,0,1,win
Brightness,1,0,lose
Brightness,0,1,tie
```

These example rows yield a signed preference of +2/3 for the first pair on brightness. Check coverage for all pairs and attributes before training. A cell without valid votes can appear as zero, just like an evenly split vote.

### Optional scoring summaries

The standalone script reads a directory of CSVs and exports 0–100 scores and plots. The training pipeline takes the original comparison CSV directly.

```bash
python process_three_point_scores.py --csv_dir "path/to/vote_csvs" --output_dir three_point_scores_output
```

### Run the analysis

Supply the recordings and votes separately. Both input paths are required. For 17 pairs, pass **34 files** explicitly because the default is 24. Adjust the paths and count for your data.

```bash
python main_pipeline.py \
  --audio-dir ./audio \
  --comparison-file ./votes/comparisons.csv \
  --sample-count 34 \
  --output-dir ./results \
  --device cpu
```

Check `mlp_results_summary.csv` for the per-attribute estimates and `baseline_comparison.csv` for the comparison with other models.

Two optional interfaces are available. Choose one after installing its dependencies.

| Interface | Command |
| --- | --- |
| Streamlit | `streamlit run app_streamlit.py` |
| Flask | `python app_flask.py` |

## Comparing with the paper

The published experiment and the working code have different feature inventories. The paper describes 63 candidate features. The current extractor names 71 features. The pipeline removes `late_energy` and `early_to_late_ratio` when those names are present, leaving 69 before attribute-specific selection. Match the feature definitions, data filtering and evaluation folds before comparing results.

For sign accuracy, check how each implementation treats zeros. In the legacy regression evaluation, a zero on either side counts as a match. Under exact three-way sign agreement, a zero target and a positive prediction disagree. Use the same rule for every baseline and report the number of ties alongside correlation, RMSE and MAE.

## 中文说明

本项目对同一首音乐的双耳版和立体声版做成对比较，按 11 个感知维度预测偏好。运行前请核对音频与评分文件的编号、双耳版与立体声版的顺序，以及平票的编码。评估时以整首音乐为单位留出测试数据，避免同一首作品的两个版本分别进入训练集和测试集。

主程序按文件名字典序读取音频，双耳版编号为偶数，立体声版紧随其后。17 对音频需要显式指定 `--sample-count 34`。论文和当前代码的候选特征数不同。复核结果时还要统一零分判定规则。全部平票和相反意见互相抵消都可能得到零分，两者的听者意见分布不同。

## Citation

Jiarui Liang, Yizhen Wang, Haitian Zhang, Huanhe Li and Yizhen Hou. [Perceptual Modeling of Binaural vs. Stereo Music Mixes: A Pairwise Differential Approach with Dimension-wise Attention](https://aes.org/publications/elibrary-page/?id=23283). *AES International Conference on Audio for Virtual and Augmented Reality and Immersive Games*, Paris, June 2026, paper 10321.

**Related project** · [SAGE-HRTF](https://github.com/JerryL12345/SAGE-HRTF) explores how the choice of measurement directions affects personalized binaural reconstruction.
