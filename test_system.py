"""
空间音频感知建模系统的单元测试
"""

import unittest
import numpy as np
import tempfile
import shutil
from pathlib import Path

from davidson_bt_model import DavidsonBTExtended
from audio_features import AudioFeatureExtractor
from perceptual_mlp import PerceptualMLP, PerceptualMLPTrainer
from data_utils import ComparisonDataManager, AudioFileOrganizer


class TestDavidsonBTModel(unittest.TestCase):
    """测试 Davidson-BT 模型"""
    
    def setUp(self):
        """设置测试装置"""
        self.n_items = 10
        np.random.seed(42)
        self.win_matrix = np.random.poisson(2, (self.n_items, self.n_items))
        self.lose_matrix = np.random.poisson(2, (self.n_items, self.n_items))
        self.tie_matrix = np.random.poisson(1, (self.n_items, self.n_items))
        
        # 清除对角线
        np.fill_diagonal(self.win_matrix, 0)
        np.fill_diagonal(self.lose_matrix, 0)
        np.fill_diagonal(self.tie_matrix, 0)
    
    def test_initialization(self):
        """测试模型初始化"""
        model = DavidsonBTExtended(n_items=self.n_items, verbose=False)
        self.assertEqual(model.n_items, self.n_items)
        self.assertIsNotNone(model.beta)
        self.assertIsNotNone(model.alpha)
    
    def test_fit_model(self):
        """测试模型拟合"""
        model = DavidsonBTExtended(
            n_items=self.n_items,
            max_iterations=100,
            verbose=False
        )
        beta_scores, alpha = model.fit(
            self.win_matrix,
            self.lose_matrix,
            self.tie_matrix
        )
        
        # 检查输出形状和范围
        self.assertEqual(beta_scores.shape, (self.n_items,))
        self.assertTrue(np.all(beta_scores >= 0))
        self.assertTrue(np.all(beta_scores <= 100))
        
        # Alpha 应该在 (0, 1)
        self.assertGreater(alpha, 0)
        self.assertLess(alpha, 1)
    
    def test_probability_prediction(self):
        """测试概率预测"""
        model = DavidsonBTExtended(
            n_items=self.n_items,
            max_iterations=100,
            verbose=False
        )
        model.fit(self.win_matrix, self.lose_matrix, self.tie_matrix)
        
        p_i, p_tie, p_j = model.predict_probabilities(0, 1)
        
        # 概率总和应为 1
        total = p_i + p_tie + p_j
        self.assertAlmostEqual(total, 1.0, places=5)
        
        # 每个概率应在 [0, 1]
        self.assertGreaterEqual(p_i, 0)
        self.assertLessEqual(p_i, 1)
        self.assertGreaterEqual(p_tie, 0)
        self.assertLessEqual(p_tie, 1)
        self.assertGreaterEqual(p_j, 0)
        self.assertLessEqual(p_j, 1)


class TestAudioFeatureExtractor(unittest.TestCase):
    """测试音频特征提取"""
    
    def setUp(self):
        """设置测试装置"""
        self.extractor = AudioFeatureExtractor(
            sr=44100,
            window_duration=1.0,
            overlap=0.0,
            device='cpu'
        )
    
    def test_initialization(self):
        """测试提取器初始化"""
        self.assertEqual(self.extractor.sr, 44100)
        self.assertEqual(self.extractor.window_duration, 1.0)
        self.assertEqual(self.extractor.window_size, 44100)
    
    def test_iacc_computation(self):
        """测试 IACC 计算"""
        # 创建合成音频
        np.random.seed(42)
        duration = 2  # 秒
        sr = 44100
        n_samples = duration * sr
        
        t = np.linspace(0, duration, n_samples)
        # 创建相关信号
        left = np.sin(2 * np.pi * 440 * t)  # 440 Hz 正弦波
        right = left + 0.1 * np.random.randn(n_samples)  # 略微有噪声的版本
        
        iacc = self.extractor._compute_iacc(left, right)
        
        # 对于相关信号，IACC 应该很高
        self.assertGreater(iacc, 0.5)
        self.assertLessEqual(iacc, 1.0)
    
    def test_ild_computation(self):
        """测试 ILD 计算"""
        np.random.seed(42)
        duration = 1
        sr = 44100
        n_samples = duration * sr
        
        left = np.random.randn(n_samples) * 1.0
        right = np.random.randn(n_samples) * 0.5  # 右声道更安静
        
        ild = self.extractor._compute_ild(left, right)
        
        # ILD 应该为正（左声道更响亮）
        self.assertGreater(ild, 0)
        # 应该在合理的 dB 范围内
        self.assertLess(ild, 20)
    
    def test_perceptual_dimensions(self):
        """测试感知维度列表"""
        dims = AudioFeatureExtractor.PERCEPTUAL_DIMENSIONS
        self.assertEqual(len(dims), 12)
        
        # 检查类别名称是否存在
        self.assertIn(AudioFeatureExtractor.BRIGHTNESS, dims)
        self.assertIn(AudioFeatureExtractor.CLARITY, dims)
        self.assertIn(AudioFeatureExtractor.LOCALIZATION_PRECISION, dims)


class TestPerceptualMLP(unittest.TestCase):
    """测试感知 MLP 模型"""
    
    def setUp(self):
        """设置测试装置"""
        self.input_dim = 8
        self.output_dim = 12
        self.model = PerceptualMLP(
            input_dim=self.input_dim,
            hidden_dim=16,
            dropout_rate=0.1,
            output_dim=self.output_dim
        )
    
    def test_model_initialization(self):
        """测试模型初始化"""
        self.assertEqual(self.model.input_dim, self.input_dim)
        self.assertEqual(self.model.output_dim, self.output_dim)
        self.assertIsNotNone(self.model.fc1)
        self.assertIsNotNone(self.model.fc2)
    
    def test_forward_pass(self):
        """测试模型前向传播"""
        import torch
        batch_size = 4
        x = torch.randn(batch_size, self.input_dim)
        
        self.model.eval()
        with torch.no_grad():
            output = self.model(x)
        
        # 检查输出形状
        self.assertEqual(output.shape, (batch_size, self.output_dim))
    
    def test_perceptual_dimensions(self):
        """测试感知维度映射"""
        dims = PerceptualMLP.PERCEPTUAL_DIM_NAMES
        self.assertEqual(len(dims), 12)
        
        # 检查所有维度名称是否存在
        expected_dims = [
            "Brightness",
            "Fullness/Thickness",
            "Clarity",
            "Spectral Balance",
            "Localization Precision",
            "Movement Continuity",
            "Source Width",
            "Source Depth",
            "Envelopment/Immersion",
            "Externalization",
            "Reverberation Quality",
            "Reverberation Energy",
        ]
        self.assertEqual(dims, expected_dims)


class TestMLPTrainer(unittest.TestCase):
    """Test MLP Trainer"""
    
    def setUp(self):
        """Set up test fixtures"""
        np.random.seed(42)
        self.X = np.random.randn(10, 8)
        self.Y = np.random.uniform(0, 100, (10, 12))
        
        self.trainer = PerceptualMLPTrainer(
            input_dim=8,
            hidden_dim=16,
            learning_rate=0.001,
            batch_size=2,
            max_epochs=10,  # Short training
            device='cpu',
            verbose=False
        )
    
    def test_trainer_initialization(self):
        """Test trainer initialization"""
        self.assertEqual(self.trainer.input_dim, 8)
        self.assertEqual(self.trainer.hidden_dim, 16)
    
    def test_loocv_training(self):
        """Test LOOCV training"""
        results = self.trainer.train_loocv(self.X, self.Y)
        
        # Check results structure
        self.assertIn('predictions', results)
        self.assertIn('correlations', results)
        self.assertIn('rmse', results)
        self.assertIn('mean_correlation', results)
        self.assertIn('mean_rmse', results)
        
        # Check shapes
        self.assertEqual(results['predictions'].shape, self.Y.shape)
        self.assertEqual(len(results['correlations']), 12)
        self.assertEqual(len(results['rmse']), 12)
        
        # Check value ranges
        self.assertGreater(results['mean_correlation'], -2)
        self.assertLess(results['mean_correlation'], 2)


class TestComparisonDataManager(unittest.TestCase):
    """Test Comparison Data Management"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.n_items = 5
        np.random.seed(42)
        self.win_matrix = np.random.poisson(2, (self.n_items, self.n_items))
        self.lose_matrix = np.random.poisson(2, (self.n_items, self.n_items))
        self.tie_matrix = np.random.poisson(1, (self.n_items, self.n_items))
        
        np.fill_diagonal(self.win_matrix, 0)
        np.fill_diagonal(self.lose_matrix, 0)
        np.fill_diagonal(self.tie_matrix, 0)
    
    def test_matrix_validation_pass(self):
        """Test valid matrix validation"""
        is_valid = ComparisonDataManager.validate_matrices(
            self.win_matrix,
            self.lose_matrix,
            self.tie_matrix
        )
        self.assertTrue(is_valid)
    
    def test_matrix_validation_fail_shape(self):
        """Test invalid matrix validation (shape mismatch)"""
        invalid_lose = self.lose_matrix[:-1]  # Remove one row
        is_valid = ComparisonDataManager.validate_matrices(
            self.win_matrix,
            invalid_lose,
            self.tie_matrix
        )
        self.assertFalse(is_valid)
    
    def test_matrix_validation_fail_diagonal(self):
        """Test invalid matrix validation (non-zero diagonal)"""
        invalid_win = self.win_matrix.copy()
        invalid_win[0, 0] = 1  # Set diagonal to 1
        is_valid = ComparisonDataManager.validate_matrices(
            invalid_win,
            self.lose_matrix,
            self.tie_matrix
        )
        self.assertFalse(is_valid)


class TestAudioFileOrganizer(unittest.TestCase):
    """Test Audio File Organization"""
    
    def setUp(self):
        """Set up test fixtures"""
        # Create temporary directory structure
        self.temp_dir = tempfile.mkdtemp()
        self.audio_dir = Path(self.temp_dir) / 'audio'
        self.audio_dir.mkdir()
        
        # Create directories
        (self.audio_dir / 'Binaural').mkdir()
        (self.audio_dir / 'Stereo').mkdir()
        
        # Create dummy files
        for rendering in ['Binaural', 'Stereo']:
            for category in ['Film', 'Pop', 'Classical']:
                for i in range(1, 3):
                    wav_file = (
                        self.audio_dir / rendering / f'{category}_{i:03d}.wav'
                    )
                    wav_file.touch()
    
    def tearDown(self):
        """Clean up temporary directory"""
        shutil.rmtree(self.temp_dir)
    
    def test_file_organization(self):
        """Test file organization"""
        organizer = AudioFileOrganizer(str(self.audio_dir))
        
        # Check that files were organized
        self.assertGreater(len(organizer.files_by_category), 0)
        
        # Check specific categories
        self.assertIn('Binaural_Film', organizer.files_by_category)
        self.assertIn('Stereo_Pop', organizer.files_by_category)
    
    def test_get_files_by_mode(self):
        """Test getting files by rendering mode"""
        organizer = AudioFileOrganizer(str(self.audio_dir))
        binaural_files = organizer.get_files_for_rendering_mode('Binaural')
        
        self.assertGreater(len(binaural_files), 0)
        # All keys should start with 'Binaural'
        for key in binaural_files.keys():
            self.assertTrue(key.startswith('Binaural'))


if __name__ == '__main__':
    unittest.main()
