"""
三分法批量处理脚本
读取所有CSV表格，按胜1/平0/负-1计算百分制分数并可视化
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False


class ThreePointScoreProcessor:
    """三分法分数处理器（胜1/平0/负-1）"""

    def __init__(self, csv_dir="信度筛选表格", output_dir="three_point_scores_output"):
        self.csv_dir = Path(csv_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

    @staticmethod
    def _compute_three_point_scores(dim_data: pd.DataFrame, samples: list) -> tuple:
        """按胜1/平0/负-1计算每个样本百分制分数。"""
        idx_map = {sample: i for i, sample in enumerate(samples)}
        points = np.zeros(len(samples), dtype=float)
        matches = np.zeros(len(samples), dtype=float)

        for _, row in dim_data.iterrows():
            i = idx_map[row['sample_i']]
            j = idx_map[row['sample_j']]
            result = row['result']

            matches[i] += 1
            matches[j] += 1

            if result == 'win':
                points[i] += 1
            elif result == 'lose':
                points[i] -= 1
            elif result == 'tie':
                points[i] += 0

        avg_points = points / np.maximum(matches, 1)
        scores_0_100 = (avg_points + 1.0) / 2.0 * 100.0
        return scores_0_100, matches

    def process_all_csvs(self):
        """处理所有CSV文件"""
        csv_files = sorted(self.csv_dir.glob("*.csv"))

        if not csv_files:
            logger.error(f"未找到CSV文件在 {self.csv_dir}")
            return

        logger.info(f"找到 {len(csv_files)} 个CSV文件")
        logger.info("=" * 70)

        all_results = []

        for csv_file in csv_files:
            logger.info(f"\n处理: {csv_file.name}")
            result = self.process_single_csv(csv_file)
            if result is not None:
                all_results.append(result)

        if all_results:
            self.save_summary(all_results)
            self.visualize_results(all_results)

        logger.info("\n" + "=" * 70)
        logger.info(f"✓ 完成！结果保存在 {self.output_dir}/")

    def process_single_csv(self, csv_file):
        """处理单个CSV文件"""
        try:
            df = pd.read_csv(csv_file)

            required_cols = ['dimension', 'sample_i', 'sample_j', 'result']
            if not all(col in df.columns for col in required_cols):
                logger.warning("  跳过（缺少必要列）")
                return None

            dimensions = df['dimension'].unique()
            logger.info(f"  维度数: {len(dimensions)}")

            bt_scores_all = {}

            for dim in dimensions:
                dim_data = df[df['dimension'] == dim]
                samples = sorted(set(dim_data['sample_i'].unique()) |
                                 set(dim_data['sample_j'].unique()))

                scores, matches = self._compute_three_point_scores(dim_data, samples)

                bt_scores_all[dim] = {
                    'samples': samples,
                    'scores': scores,
                    'matches': matches,
                }

            self.save_csv_scores(csv_file.stem, bt_scores_all)

            return {
                'csv_name': csv_file.stem,
                'bt_scores': bt_scores_all,
            }

        except Exception as e:
            logger.error(f"  错误: {e}")
            return None

    def save_csv_scores(self, csv_name, bt_scores_all):
        """保存单个CSV的分数"""
        rows = []
        for dim, data in bt_scores_all.items():
            for sample, score, match_cnt in zip(data['samples'], data['scores'], data['matches']):
                rows.append({
                    'CSV文件': csv_name,
                    '维度': dim,
                    '样本': sample,
                    '三分法BT分数': score,
                    '比较次数': int(match_cnt),
                })

        df_scores = pd.DataFrame(rows)
        output_file = self.output_dir / f"{csv_name}_three_point_scores.csv"
        df_scores.to_csv(output_file, index=False, encoding='utf-8-sig')
        logger.info(f"  ✓ 保存: {output_file.name}")

    def save_summary(self, all_results):
        """保存汇总结果"""
        summary_rows = []

        for result in all_results:
            csv_name = result['csv_name']
            bt_scores = result['bt_scores']

            for dim, data in bt_scores.items():
                scores = data['scores']
                summary_rows.append({
                    'CSV文件': csv_name,
                    '维度': dim,
                    '样本数': len(scores),
                    '平均分': np.mean(scores),
                    '标准差': np.std(scores),
                    '最小分': np.min(scores),
                    '最大分': np.max(scores),
                })

        df_summary = pd.DataFrame(summary_rows)
        summary_file = self.output_dir / "three_point_scores_summary.csv"
        df_summary.to_csv(summary_file, index=False, encoding='utf-8-sig')
        logger.info(f"\n✓ 汇总保存: {summary_file.name}")

    def visualize_results(self, all_results):
        """可视化分数"""
        for result in all_results:
            self.plot_heatmap(result)

        self.plot_score_distribution(all_results)

    def plot_heatmap(self, result):
        """绘制单个CSV的分数热力图"""
        csv_name = result['csv_name']
        bt_scores = result['bt_scores']

        dimensions = list(bt_scores.keys())
        if not dimensions:
            return

        max_samples = max(len(data['scores']) for data in bt_scores.values())
        score_matrix = np.full((len(dimensions), max_samples), np.nan)

        for i, dim in enumerate(dimensions):
            scores = bt_scores[dim]['scores']
            score_matrix[i, :len(scores)] = scores

        plt.figure(figsize=(14, 8))
        sns.heatmap(
            score_matrix,
            annot=True,
            fmt='.1f',
            cmap='RdYlGn',
            xticklabels=[f'S{i}' for i in range(max_samples)],
            yticklabels=dimensions,
            cbar_kws={'label': '三分法BT分数 (0-100)'},
            vmin=0,
            vmax=100,
        )

        plt.title(f'三分法BT分数热力图 - {csv_name}', fontsize=14, pad=15)
        plt.xlabel('样本编号', fontsize=12)
        plt.ylabel('感知维度', fontsize=12)
        plt.tight_layout()

        fig_file = self.output_dir / f"{csv_name}_heatmap.png"
        plt.savefig(fig_file, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"  ✓ 热力图: {fig_file.name}")

    def plot_score_distribution(self, all_results):
        """绘制分数分布箱线图"""
        score_data = []

        for result in all_results:
            csv_name = result['csv_name']
            bt_scores = result['bt_scores']

            for dim, data in bt_scores.items():
                for score in data['scores']:
                    score_data.append({
                        'CSV': csv_name,
                        '维度': dim,
                        '三分法BT分数': score,
                    })

        if not score_data:
            return

        df_scores = pd.DataFrame(score_data)

        plt.figure(figsize=(16, 6))
        dimensions = df_scores['维度'].unique()
        box_data = [df_scores[df_scores['维度'] == dim]['三分法BT分数'].values for dim in dimensions]

        bp = plt.boxplot(box_data, labels=dimensions, patch_artist=True)

        for patch in bp['boxes']:
            patch.set_facecolor('lightblue')
            patch.set_alpha(0.7)

        plt.xticks(rotation=45, ha='right')
        plt.xlabel('感知维度', fontsize=12)
        plt.ylabel('三分法BT分数', fontsize=12)
        plt.title('三分法BT分数分布（所有CSV文件汇总）', fontsize=14, pad=15)
        plt.grid(True, alpha=0.3, axis='y')
        plt.ylim(0, 100)
        plt.tight_layout()

        fig_file = self.output_dir / "score_distribution.png"
        plt.savefig(fig_file, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"✓ 分布图: {fig_file.name}")


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='三分法分数批量处理')
    parser.add_argument('--csv_dir', default='信度筛选表格', help='CSV文件目录')
    parser.add_argument('--output_dir', default='three_point_scores_output', help='输出目录')

    args = parser.parse_args()

    processor = ThreePointScoreProcessor(csv_dir=args.csv_dir, output_dir=args.output_dir)
    processor.process_all_csvs()


if __name__ == '__main__':
    main()
