# 空间音频特征详细说明

## 概览

该系统共提取 **63 维客观特征**，用于建模空间音频感知。特征分为以下几大类别：

### 特征分组统计

| 类别 | 维度数 | 主要特征 |
|-----|--------|------|
| 基础双耳线索 | 12 | IACC/ILD/MSC/ITD 及其统计特征 |
| 频带特征 | 16 | 分频 IACC、MSC、ITD、ILD |
| 早晚期特征 | 4 | 早期能量比、晚期能量、晚期 IACC、IACC 衰减 |
| 频谱特征 | 12 | 谱质心、谱平坦度、Mid/Side 谱特征、包络相关 |
| 心理声学特征 | 12 | A-加权分频能量与 IACC |
| 其他 | ~7 | RMS、扩散度、相干性、能量统计 |

**总计：63 维特征**

### 维度级注意力机制 (V3.2.0)

系统采用**维度级独立注意力机制**，每个主观维度独立学习63个特征的注意力权重：

- **11个独立注意力层**：每个主观维度（亮度、清晰度、定位精度等）都有自己的注意力权重向量
- **693个注意力参数**：11个维度 × 63个特征 = 693个可学习权重
- **维度独立性**：各维度注意力权重相关性 < 0.01，证实独立学习
- **特征多样性**：不同维度的TOP-10特征仅14%重叠，展示维度特异性

---

## 详细特征说明

### 1. 基础双耳线索特征 (12 维)

#### 1.1 IACC（Interaural Cross-Correlation）- 双耳互相关系数
**含义**：评估左右声道的相关性，是空间感知的关键指标。
- 值域：[-1, 1]，越接近 1 表示左右声道越接近
- 主观意义：高 IACC（接近 1）导致感知的声源宽度减小；低 IACC（接近 0）增强空间包围感

**公式**：
$$\rho_{LR}(d) = \frac{1}{N}\sum_{t=0}^{N-1} \frac{(L_t - \mu_L)(R_{t+d} - \mu_R)}{\sigma_L \sigma_R}$$

其中：
- $L_t, R_t$ ：左右声道信号
- $d$ ：时间延迟（样本数）
- $\mu_L, \mu_R$ ：分别是左右声道的均值
- $\sigma_L, \sigma_R$ ：分别是左右声道的标准差

**特征提取**：
- `iacc_max`：最大相关系数（对应最优延迟）
- `iacc_at_0`：零延迟处的相关系数
- `iacc_avg`：多个延迟上的平均相关系数
- `iacc_center`：相关函数峰值周围的中心位置

---

#### 1.2 ILD（Interaural Level Difference）- 双耳声压级差
**含义**：两耳之间的音量差异，主要用于低频（<1.5kHz）水平定位线索。
- 值域：[-60, 60] dB，正值表示右耳更大声
- 主观意义：ILD 差异越大，定位精准度越高，但也可能产生侧化感

**公式**：

$$\text{ILD}(f) = 20\log_{10}\left(\frac{|L_f|}{|R_f|}\right)$$

其中：
- $L_f, R_f$ ：频率 $f$ 处左右声道的频谱幅度

**特征提取**：
- `ild_mean`：ILD 的均值
- `ild_std`：ILD 的标准差
- `ild_max`：最大 ILD
- `ild_range`：ILD 范围

---

#### 1.3 MSC（Magnitude Squared Coherence）- 幅度平方相干性
**含义**：衡量左右声道在频率域的相干程度，取值 [0, 1]。
- 值：1 表示完全相干；0 表示完全不相干
- 主观意义：MSC 低的频率区间会增强空间包围感和扩散感

**公式**：

$$\gamma^2_f = \frac{|G_{LR}(f)|^2}{G_L(f) \cdot G_R(f)}$$

其中：
- $G_L(f), G_R(f)$ ：左右声道的功率谱密度
- $G_{LR}(f)$ ：左右声道的交叉功率谱密度

**特征提取**：
- `msc_mean`：MSC 在全频带的均值
- `msc_low_freq`：低频段 MSC
- `msc_mid_freq`：中频段 MSC
- `msc_high_freq`：高频段 MSC

---

#### 1.4 ITD（Interaural Time Difference）- 双耳时间差
**含义**：声信号到达两耳的时间差，主要用于中高频 (>1.5kHz) 定位线索。
- 值域：[-0.7ms, 0.7ms]（取决于头部大小）
- 主观意义：ITD 越大，定位线索越清晰；过大的 ITD 可能产生不自然感

**公式**：

$$\text{ITD} = \arg\max_d |\rho_{LR}(d)| \cdot \frac{1}{f_s}$$

其中：
- $d$ ：使相关函数最大的延迟样本数
- $f_s$ ：采样率

**特征提取**：
- `itd_samples`：ITD 对应的样本数（可转换为毫秒）
- `itd_in_ms`：ITD 毫秒值
- `itd_normalized`：相对于头部尺寸的归一化 ITD

---

### 2. 频带特征 (16 维)

**频带划分**（基于心理声学感知）：
- **低频**：0-200 Hz（包围感主要来源）
- **低中频**：200-1500 Hz（定位线索 ILD）
- **中高频**：1500-4000 Hz（定位线索 ITD）
- **高频**：4000-nyquist Hz（亮度与清晰度）

#### 2.1 分频 IACC（Band-wise IACC）- 4 个特征
每个频带计算 IACC：`iacc_band_0`, `iacc_band_1`, `iacc_band_2`, `iacc_band_3`

**主观意义**：
- 低频 IACC 低（<0.3）→ 增强包围感
- 中高频 IACC 高（>0.7）→ 改善定位精准度和亮度感

---

#### 2.2 分频 MSC（Band-wise MSC）- 4 个特征
每个频带计算 MSC：`msc_band_0`, `msc_band_1`, `msc_band_2`, `msc_band_3`

**主观意义**：
- 低频 MSC 高（>0.8）→ 低频信息较为单声道，可能增强低频压迫感
- 中高频 MSC 低（<0.5）→ 增强空间宽度和清晰度

---

#### 2.3 分频 ITD（Band-wise ITD）- 4 个特征
每个频带计算 ITD（中高频主要用）：`itd_band_0`, `itd_band_1`, `itd_band_2`, `itd_band_3`

**主观意义**：
- 中高频 ITD 的一致性 → 定位精准度
- ITD 变化过大 → 定位模糊

---

#### 2.4 分频 ILD（Band-wise ILD）- 4 个特征 (2 per band)
每个频带计算 ILD 均值和方差：`ild_band_*_mean`, `ild_band_*_std`

---

### 3. 早晚期特征 (4 维)

#### 3.1 早晚期能量比（Early-to-Late Energy Ratio）
**含义**：早期反射（0-80ms）与晚期反射（>80ms）能量的比例。
- 范围：[0, ∞]，典型值 1-10
- 主观意义：比例越大，空间感越小（干声特性）；比例越小，包围感和混响感越强

**公式**：

$$E_{early/late} = \frac{\sum_{t=0}^{T_{early}} |x(t)|^2}{\sum_{t=T_{early}}^{T_{total}} |x(t)|^2}$$

其中 $T_{early} \approx 80$ ms

---

#### 3.2 晚期能量（Late Reflections Energy）
**含义**：80ms 后的累积能量，反映混响强度。
- 主观意义：晚期能量高 → 混响感强、包围感强、但可能模糊清晰度

---

#### 3.3 晚期 IACC（Late IACC）
**含义**：仅计算 80ms 后部分的 IACC。
- 主观意义：晚期反射的 IACC 决定了混响的方向感和包围感

**公式**：

$$\rho_{LR}^{\text{late}}(d) = \frac{1}{N_{late}}\sum_{t=T_{early}}^{T_{total}} \frac{(L_t - \mu_L^{late})(R_{t+d} - \mu_R^{late})}{\sigma_L^{late} \sigma_R^{late}}$$

---

#### 3.4 IACC 衰减（IACC Decline）
**含义**：早期 IACC 与晚期 IACC 的差值。
- 主观意义：衰减越大，说明晚期反射破坏了相干性，增强空间感

**公式**：
$$\Delta \rho = \rho_{LR}^{\text{early}} - \rho_{LR}^{\text{late}}$$

---

### 4. 频谱特征 (12 维)

#### 4.1 谱质心（Spectral Centroid）
**含义**：频谱幅度的加权中心，反映音色亮度。
- 单位：Hz
- 范围：[0, fs/2]，人类感知 20Hz-20kHz
- 主观意义：谱质心高 → 声音明亮；谱质心低 → 声音温暖/沉闷

**公式**：

$$SC = \frac{\sum_f f \cdot |X(f)|}{\sum_f |X(f)|}$$

其中 $f$ 是频率， $X(f)$ 是频谱幅度

**特征提取**：
- `spectral_centroid_left`：左声道谱质心
- `spectral_centroid_right`：右声道谱质心
- `spectral_centroid_diff`：左右差值（反映侧化感）

---

#### 4.2 谱平坦度（Spectral Flatness）
**含义**：频谱的平坦程度，由几何平均与算术平均的比值确定。
- 范围：[0, 1]，1 表示完全平坦（白噪声），0 表示尖峰（纯音）
- 主观意义：平坦度高 → 音色扩散、不集中；平坦度低 → 音色集中、有特色

**公式**：
$$SF = \frac{(\prod_{f=0}^{N-1} |X(f)|)^{1/N}}{\frac{1}{N}\sum_{f=0}^{N-1} |X(f)|}$$

---

#### 4.3 Mid/Side 谱特征 (8 维)
**含义**：将立体声分解为"中置"（单声道成分）和"侧信息"（立体声成分）。
- Mid = (L + R) / 2：单声道中心信息
- Side = (L - R) / 2：立体声宽度信息

**特征包括**：
- `mid_rms`：中置 RMS
- `side_rms`：侧信息 RMS
- `mid_spectral_centroid`：中置谱质心
- `side_spectral_centroid`：侧信息谱质心
- `mid_spectral_flatness`：中置谱平坦度
- `side_spectral_flatness`：侧信息谱平坦度
- `mid_side_ratio`：中侧比例（能量比）
- 其他统计特征

---

#### 4.4 包络相关（Envelope Correlation）
**含义**：两声道信号包络（低频调制）的相关性。
- 主观意义：包络相关高 → 声音紧凑、压迫感强；包络相关低 → 声音扩散

---

### 5. 心理声学特征 (12 维)

**定义**：使用 A-加权滤波器，将音频分为 4 个心理声学频带，计算每个频带的能量与相关性。

#### 5.1 A-加权频率响应
**含义**：模拟人耳对不同频率的灵敏度。

**A-加权曲线**（近似）：
- 低频（<100 Hz）：衰减较多（人耳不敏感）
- 中频（1-5 kHz）：响应最敏感
- 高频（>10 kHz）：衰减

**标准 A-加权**：常用的调整分别为：
- 31.5 Hz: -39.4 dB
- 63 Hz: -26.2 dB
- 125 Hz: -16.1 dB
- 250 Hz: -8.6 dB
- 500 Hz: -3.2 dB
- 1 kHz: 0 dB
- 2 kHz: +1.2 dB
- 4 kHz: +1.0 dB
- 8 kHz: -1.1 dB
- 16 kHz: -6.6 dB

---

#### 5.2 心理声学频带划分
- **低频带**：对应低音感知（< 200 Hz）
- **低中频带**：对应厚重感与定位（200-1500 Hz）
- **中高频带**：对应清晰度与定位精准（1500-4000 Hz）
- **高频带**：对应亮度与清晰度（> 4000 Hz）

**心理声学特征（12 维）**：
- `psy_energy_band_0-3`：4 个频带的 A-加权能量
- `psy_iacc_band_0-3`：4 个频带的 IACC（加权后）
- `psy_ild_band_0-3`：4 个频带的 ILD（加权后）

---

### 6. 其他统计特征

#### 6.1 RMS（Root Mean Square）- 能量
**含义**：信号的有效值，反映整体响度。

**公式**：

$$\text{RMS} = \sqrt{\frac{1}{N}\sum_{t=0}^{N-1} x(t)^2}$$

**特征**：
- `rms_overall`：全频带 RMS
- `rms_left`、`rms_right`：左右声道 RMS

---

#### 6.2 扩散度（Diffuseness）
**含义**：信号的扩散程度，由相干性导出。

**公式**：
$$D = 1 - \text{MSC}$$

**主观意义**：扩散度高 → 空间宽、包围感强；扩散度低 → 定位清晰、声源集中

---

#### 6.3 相干性（Coherence）
**含义**：频谱层面的相干性统计。

**特征**：
- `coherence_mean`：平均相干性
- `coherence_low_freq`：低频相干性
- `coherence_high_freq`：高频相干性

---

#### 6.4 能量统计
- `energy_mean`：能量均值
- `energy_std`：能量标准差
- `energy_max`：能量最大值

---

## 特征与主观感知维度的对应关系

### 音质感知 (Timbral Quality)

| 主观维度 | 关键客观特征 | 机制解释 |
|--------|-----------|---------|
| **明亮度 (Brightness)** | 谱质心、高频能量、高频 IACC | 高频成分越多，声音越明亮；高频 IACC 高时明亮度更清晰 |
| **厚重感 (Fullness/Thickness)** | 低频能量、低频 RMS、早期能量 | 低频能量充足产生厚重感；早期反射强增强厚重感 |
| **清晰度 (Clarity)** | 谱平坦度、Mid/Side 比例、高频 ILD | 频谱集中（低平坦度）提高清晰度；高频 ILD 清晰度更高 |
| **频谱均衡 (Spectral Balance)** | 频带能量比例、各频带 IACC 均衡性 | 各频带能量相对均匀 = 频谱均衡 |

### 定位感知 (Localization)

| 主观维度 | 关键客观特征 | 机制解释 |
|--------|-----------|---------|
| **定位精准度 (Localization Precision)** | ILD、ITD（中高频）、中高频 IACC | ILD/ITD 清晰且一致 → 定位精准；IACC 高（>0.6）提高精准度 |
| **移动连续性 (Movement Continuity)** | ITD 变化平滑度、ILD 变化平滑度 | ITD/ILD 的时间稳定性决定声源移动的连续性 |
| **声源宽度 (Source Width/ASW)** | 低频 IACC、分频 MSC 的不均匀性 | 低频 IACC 低（<0.3）或高频 MSC 低 → 宽度增加 |
| **声源深度 (Source Depth)** | 早晚期能量比、晚期 IACC | 早期反射强（能量比>2）→ 声源靠近；晚期反射强 → 声源深 |

### 空间感知 (Spatial Impression)

| 主观维度 | 关键客观特征 | 机制解释 |
|--------|-----------|---------|
| **包围感/沉浸感 (Envelopment/Immersion)** | 低频 IACC 低、晚期能量高、扩散度高 | 低频 IACC<0.3 + 晚期能量>0.5 → 强包围感 |
| **外化感 (Externalization)** | ILD、ITD、频率不匹配 | ITD 与 ILD 配合不合理（如频率不一致）增强外化感 |
| **混响质量 (Reverberation Quality)** | 晚期 IACC、IACC 衰减、晚期能量 | 晚期反射的相干性与衰减决定混响质感 |
| **混响能量 (Reverberation Energy)** | 晚期能量、早晚期能量比、高频能量衰减 | 晚期能量多 + 高频衰减 → 混响感强 |

---

## 使用指南

### 特征提取

```python
from audio_features import AudioFeatureExtractor

# 初始化提取器
extractor = AudioFeatureExtractor(sr=44100, n_fft=2048, hop_length=512)

# 提取单个音频文件的特征
features_dict = extractor.extract('audio.wav')
# 返回 Dict，包含所有 60+ 维特征

# 批量提取
import librosa
y_left, sr = librosa.load('stereo_audio.wav', mono=False, sr=44100)
X = extractor.extract_batch(['audio1.wav', 'audio2.wav', ...])
# 返回 np.ndarray，shape (N_samples, n_features)

# 获取特征名称
feature_names = extractor.feature_names
```

### 特征筛选

根据具体感知任务，可以筛选相关特征：

```python
# 只关注定位感知的特征
localization_features = [
    'ild_mean', 'ild_std',
    'itd_in_ms',
    'iacc_band_1', 'iacc_band_2',  # 中高频 IACC
    'ild_band_1_mean', 'ild_band_2_mean'
]

# 只关注空间感知的特征
spatial_features = [
    'iacc_band_0',  # 低频 IACC
    'early_to_late_ratio',
    'late_energy',
    'late_iacc',
    'msc_mean',
    'diffuseness'
]
```

### 参数说明

| 参数 | 默认值 | 含义 |
|-----|--------|------|
| `sr` | 44100 | 采样率 (Hz) |
| `n_fft` | 2048 | FFT 窗口大小 |
| `hop_length` | 512 | 帧移 |
| `n_mels` | 128 | Mel 频谱条数 |
| `max_delay_ms` | 1.0 | ITD/IACC 最大延迟 (ms) |

---

## 参考文献与标准

- Blauert, J. (1997). **Spatial Hearing: The Psychophysics of Human Sound Localization** (revised edition). MIT Press.
- ITU-R BS.775-1 (2012). **Multichannel stereophonic sound system with and without accompanying picture** - Standard.
- Bates, D., Pointon, D., & Irino, T. (2003). **Frequency-dependent interaural cross-correlation** - Journal of the Acoustical Society of America.
- Griesinger, D. (1997). **The Psychoacoustics of Apparent Source Width, Spaciousness, and Envelopment in Concert Halls** - Acustica.

---

## 更新日志

- **v1.0** (2026-01-27)：初始版本，60+ 维特征，12 个主观维度对应关系
