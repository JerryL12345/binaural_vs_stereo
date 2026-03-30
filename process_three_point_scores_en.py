"""
Three-point score processing script (English)
Reads all CSV files and computes normalized scores using win=1, tie=0, lose=-1.
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class ThreePointScoreProcessor:
    """Process CSV files and compute three-point scores."""

    def __init__(self, csv_dir: str = "信度筛选表格", output_dir: str = "three_point_scores_output"):
        self.csv_dir = Path(csv_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

    @staticmethod
    def _compute_three_point_scores(dim_data: pd.DataFrame, samples: list) -> tuple:
        """Compute 0-100 scores from win=1, tie=0, lose=-1."""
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
        """Process all CSV files."""
        csv_files = sorted(self.csv_dir.glob("*.csv"))
        logger.info(f"Found {len(csv_files)} CSV files\n")

        all_results = []
        for csv_file in csv_files:
            logger.info(f"Processing: {csv_file.name}")
            result = self.process_single_csv(csv_file)
            if result:
                all_results.append(result)
                self.create_single_csv_visualizations(result)

        if all_results:
            self.save_summary(all_results)
            self.create_visualizations(all_results)

        logger.info(f"\n{'=' * 70}")
        logger.info(f"All processing completed! Generated {len(all_results)} CSV reports with visualizations.")
        logger.info(f"Results saved to: {self.output_dir.absolute()}")
        logger.info(f"{'=' * 70}")

    def process_single_csv(self, csv_file: Path):
        """Process a single CSV file."""
        try:
            df = pd.read_csv(csv_file)
            dimensions = df['dimension'].unique()
            logger.info(f"  Dimensions: {len(dimensions)}")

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
            logger.error(f"  Error: {e}")
            return None

    def save_csv_scores(self, csv_name, bt_scores_all):
        """Save scores for a single CSV."""
        rows = []
        for dim, data in bt_scores_all.items():
            for sample, score, match_cnt in zip(data['samples'], data['scores'], data['matches']):
                rows.append({
                    'csv_file': csv_name,
                    'dimension': dim,
                    'sample_id': sample,
                    'three_point_bt_score': score,
                    'matches': int(match_cnt),
                })

        df_scores = pd.DataFrame(rows)
        output_file = self.output_dir / f"{csv_name}_three_point_scores.csv"
        df_scores.to_csv(output_file, index=False)
        logger.info(f"  Saved: {output_file.name}")

    def save_summary(self, all_results):
        """Save summary of all results."""
        summary_rows = []

        for result in all_results:
            csv_name = result['csv_name']
            bt_scores = result['bt_scores']

            for dim, data in bt_scores.items():
                scores = data['scores']
                summary_rows.append({
                    'csv_file': csv_name,
                    'dimension': dim,
                    'mean_score': np.mean(scores),
                    'std_score': np.std(scores),
                    'min_score': np.min(scores),
                    'max_score': np.max(scores),
                })

        df_summary = pd.DataFrame(summary_rows)
        summary_file = self.output_dir / "summary_statistics.csv"
        df_summary.to_csv(summary_file, index=False)
        logger.info(f"\nSummary saved: {summary_file.name}")

    def create_single_csv_visualizations(self, result):
        """Create visualizations for a single CSV file."""
        csv_name = result['csv_name']
        bt_scores = result['bt_scores']

        data = []
        for dim, scores_data in bt_scores.items():
            for sample, score in zip(scores_data['samples'], scores_data['scores']):
                data.append({
                    'dimension': dim,
                    'sample_id': sample,
                    'three_point_bt_score': score,
                })

        df = pd.DataFrame(data)
        self.plot_single_heatmap(df, bt_scores, csv_name)
        self.plot_single_heatmap_bw(df, bt_scores, csv_name)
        self.plot_single_dimension_boxplot(df, csv_name)
        self.plot_single_dimension_boxplot_bw(df, csv_name)
        self.plot_single_sample_boxplot(df, csv_name)
        self.plot_single_sample_boxplot_bw(df, csv_name)

    def plot_single_heatmap(self, df, bt_scores, csv_name):
        dimensions = list(bt_scores.keys())
        all_samples = set()
        for data in bt_scores.values():
            all_samples.update(data['samples'])
        samples = sorted(all_samples)

        score_matrix = np.full((len(dimensions), len(samples)), np.nan)
        for i, dim in enumerate(dimensions):
            for sample, score in zip(bt_scores[dim]['samples'], bt_scores[dim]['scores']):
                j = samples.index(sample)
                score_matrix[i, j] = score

        plt.figure(figsize=(max(14, len(samples) * 0.6), max(8, len(dimensions) * 0.5)))
        sns.heatmap(
            score_matrix,
            annot=True,
            fmt='.1f',
            cmap='RdYlGn',
            center=50,
            vmin=0,
            vmax=100,
            xticklabels=samples,
            yticklabels=dimensions,
            cbar_kws={'label': 'Three-point BT Score (0-100)'},
            annot_kws={'fontsize': 6},
        )
        plt.title(f'Scores - {csv_name}', fontsize=14, pad=15)
        plt.xlabel('Sample ID', fontsize=11)
        plt.ylabel('Perceptual Dimension', fontsize=11)
        plt.tight_layout()
        plt.savefig(self.output_dir / f'{csv_name}_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()

    def plot_single_heatmap_bw(self, df, bt_scores, csv_name):
        dimensions = list(bt_scores.keys())
        all_samples = set()
        for data in bt_scores.values():
            all_samples.update(data['samples'])
        samples = sorted(all_samples)

        score_matrix = np.full((len(dimensions), len(samples)), np.nan)
        for i, dim in enumerate(dimensions):
            for sample, score in zip(bt_scores[dim]['samples'], bt_scores[dim]['scores']):
                j = samples.index(sample)
                score_matrix[i, j] = score

        plt.figure(figsize=(max(14, len(samples) * 0.6), max(8, len(dimensions) * 0.5)))
        sns.heatmap(
            score_matrix,
            annot=True,
            fmt='.1f',
            cmap='Greys',
            center=50,
            vmin=0,
            vmax=100,
            xticklabels=samples,
            yticklabels=dimensions,
            cbar_kws={'label': 'Three-point BT Score (0-100)'},
            annot_kws={'fontsize': 6},
        )
        plt.title(f'Scores - {csv_name} (B&W)', fontsize=14, pad=15)
        plt.xlabel('Sample ID', fontsize=11)
        plt.ylabel('Perceptual Dimension', fontsize=11)
        plt.tight_layout()
        plt.savefig(self.output_dir / f'{csv_name}_heatmap_bw.png', dpi=300, bbox_inches='tight')
        plt.close()

    def plot_single_dimension_boxplot(self, df, csv_name):
        plt.figure(figsize=(12, 7))
        dim_order = df.groupby('dimension')['three_point_bt_score'].median().sort_values(ascending=False).index
        sns.boxplot(data=df, x='dimension', y='three_point_bt_score', order=dim_order, palette='Set2')
        plt.xticks(rotation=45, ha='right', fontsize=9)
        plt.title(f'Score by Dimension - {csv_name}', fontsize=14, pad=15)
        plt.xlabel('Perceptual Dimension', fontsize=11)
        plt.ylabel('Three-point BT Score (0-100)', fontsize=11)
        plt.ylim(0, 100)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.output_dir / f'{csv_name}_boxplot_dimension.png', dpi=300, bbox_inches='tight')
        plt.close()

    def plot_single_dimension_boxplot_bw(self, df, csv_name):
        plt.figure(figsize=(12, 7))
        dim_order = df.groupby('dimension')['three_point_bt_score'].median().sort_values(ascending=False).index
        bp = sns.boxplot(data=df, x='dimension', y='three_point_bt_score', order=dim_order, color='lightgray', linewidth=1.5)

        for patch in bp.patches:
            patch.set_facecolor('white')
            patch.set_edgecolor('black')
            patch.set_linewidth(1.5)

        plt.xticks(rotation=45, ha='right', fontsize=9)
        plt.title(f'Score by Dimension - {csv_name} (B&W)', fontsize=14, pad=15)
        plt.xlabel('Perceptual Dimension', fontsize=11)
        plt.ylabel('Three-point BT Score (0-100)', fontsize=11)
        plt.ylim(0, 100)
        plt.grid(axis='y', alpha=0.3, color='gray', linestyle='--')
        plt.tight_layout()
        plt.savefig(self.output_dir / f'{csv_name}_boxplot_dimension_bw.png', dpi=300, bbox_inches='tight')
        plt.close()

    def plot_single_sample_boxplot(self, df, csv_name):
        plt.figure(figsize=(max(14, len(df['sample_id'].unique()) * 0.4), 7))
        sample_order = sorted(df['sample_id'].unique())
        sns.boxplot(data=df, x='sample_id', y='three_point_bt_score', order=sample_order, palette='pastel')
        plt.xticks(rotation=90, fontsize=8)
        plt.title(f'Score by Sample - {csv_name}', fontsize=14, pad=15)
        plt.xlabel('Sample ID', fontsize=11)
        plt.ylabel('Three-point BT Score (0-100)', fontsize=11)
        plt.ylim(0, 100)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.output_dir / f'{csv_name}_boxplot_sample.png', dpi=300, bbox_inches='tight')
        plt.close()

    def plot_single_sample_boxplot_bw(self, df, csv_name):
        plt.figure(figsize=(max(14, len(df['sample_id'].unique()) * 0.4), 7))
        sample_order = sorted(df['sample_id'].unique())
        bp = sns.boxplot(data=df, x='sample_id', y='three_point_bt_score', order=sample_order, color='lightgray', linewidth=1.5)

        for patch in bp.patches:
            patch.set_facecolor('white')
            patch.set_edgecolor('black')
            patch.set_linewidth(1.5)

        plt.xticks(rotation=90, fontsize=8)
        plt.title(f'Score by Sample - {csv_name} (B&W)', fontsize=14, pad=15)
        plt.xlabel('Sample ID', fontsize=11)
        plt.ylabel('Three-point BT Score (0-100)', fontsize=11)
        plt.ylim(0, 100)
        plt.grid(axis='y', alpha=0.3, color='gray', linestyle='--')
        plt.tight_layout()
        plt.savefig(self.output_dir / f'{csv_name}_boxplot_sample_bw.png', dpi=300, bbox_inches='tight')
        plt.close()

    def create_visualizations(self, all_results):
        logger.info("\nCreating overall visualizations...")

        all_data = []
        for result in all_results:
            csv_name = result['csv_name']
            for dim, data in result['bt_scores'].items():
                for sample, score in zip(data['samples'], data['scores']):
                    all_data.append({
                        'csv_file': csv_name,
                        'dimension': dim,
                        'sample_id': sample,
                        'three_point_bt_score': score,
                    })

        if not all_data:
            return

        df_all = pd.DataFrame(all_data)
        self.plot_overall_heatmap(df_all)
        self.plot_overall_heatmap_bw(df_all)
        self.plot_dimension_boxplot(df_all)
        self.plot_dimension_boxplot_bw(df_all)
        self.plot_sample_boxplot(df_all)
        self.plot_sample_boxplot_bw(df_all)

    def plot_overall_heatmap(self, df_all):
        pivot_data = df_all.groupby(['dimension', 'sample_id'])['three_point_bt_score'].mean().reset_index()
        heatmap_data = pivot_data.pivot(index='dimension', columns='sample_id', values='three_point_bt_score')

        plt.figure(figsize=(16, 10))
        sns.heatmap(
            heatmap_data,
            annot=True,
            fmt='.1f',
            cmap='RdYlGn',
            center=50,
            vmin=0,
            vmax=100,
            cbar_kws={'label': 'Three-point BT Score (0-100)'},
            annot_kws={'fontsize': 6},
        )
        plt.title('Score Heatmap (Averaged Across All CSV Files)', fontsize=16, pad=20)
        plt.xlabel('Sample ID', fontsize=12)
        plt.ylabel('Perceptual Dimension', fontsize=12)
        plt.tight_layout()
        plt.savefig(self.output_dir / 'overall_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()

    def plot_overall_heatmap_bw(self, df_all):
        pivot_data = df_all.groupby(['dimension', 'sample_id'])['three_point_bt_score'].mean().reset_index()
        heatmap_data = pivot_data.pivot(index='dimension', columns='sample_id', values='three_point_bt_score')

        plt.figure(figsize=(16, 10))
        sns.heatmap(
            heatmap_data,
            annot=True,
            fmt='.1f',
            cmap='Greys',
            center=50,
            vmin=0,
            vmax=100,
            cbar_kws={'label': 'Three-point BT Score (0-100)'},
            annot_kws={'fontsize': 6},
        )
        plt.title('Score Heatmap - Averaged Across All CSV Files (B&W)', fontsize=16, pad=20)
        plt.xlabel('Sample ID', fontsize=12)
        plt.ylabel('Perceptual Dimension', fontsize=12)
        plt.tight_layout()
        plt.savefig(self.output_dir / 'overall_heatmap_bw.png', dpi=300, bbox_inches='tight')
        plt.close()

    def plot_dimension_boxplot(self, df_all):
        plt.figure(figsize=(14, 8))
        dim_order = df_all.groupby('dimension')['three_point_bt_score'].median().sort_values(ascending=False).index
        sns.boxplot(data=df_all, x='dimension', y='three_point_bt_score', order=dim_order, palette='Set2')
        plt.xticks(rotation=45, ha='right')
        plt.title('Score Distribution by Dimension', fontsize=16, pad=20)
        plt.xlabel('Perceptual Dimension', fontsize=12)
        plt.ylabel('Three-point BT Score (0-100)', fontsize=12)
        plt.ylim(0, 100)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.output_dir / 'boxplot_by_dimension.png', dpi=300, bbox_inches='tight')
        plt.close()

    def plot_dimension_boxplot_bw(self, df_all):
        plt.figure(figsize=(14, 8))
        dim_order = df_all.groupby('dimension')['three_point_bt_score'].median().sort_values(ascending=False).index
        bp = sns.boxplot(data=df_all, x='dimension', y='three_point_bt_score', order=dim_order, color='lightgray', linewidth=1.5)

        for patch in bp.patches:
            patch.set_facecolor('white')
            patch.set_edgecolor('black')
            patch.set_linewidth(1.5)

        plt.xticks(rotation=45, ha='right')
        plt.title('Score Distribution by Dimension (B&W)', fontsize=16, pad=20)
        plt.xlabel('Perceptual Dimension', fontsize=12)
        plt.ylabel('Three-point BT Score (0-100)', fontsize=12)
        plt.ylim(0, 100)
        plt.grid(axis='y', alpha=0.3, color='gray', linestyle='--')
        plt.tight_layout()
        plt.savefig(self.output_dir / 'boxplot_by_dimension_bw.png', dpi=300, bbox_inches='tight')
        plt.close()

    def plot_sample_boxplot(self, df_all):
        plt.figure(figsize=(18, 8))
        sample_order = sorted(df_all['sample_id'].unique())
        sns.boxplot(data=df_all, x='sample_id', y='three_point_bt_score', order=sample_order, palette='pastel')
        plt.xticks(rotation=90, fontsize=8)
        plt.title('Score Distribution by Sample', fontsize=16, pad=20)
        plt.xlabel('Sample ID', fontsize=12)
        plt.ylabel('Three-point BT Score (0-100)', fontsize=12)
        plt.ylim(0, 100)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.output_dir / 'boxplot_by_sample.png', dpi=300, bbox_inches='tight')
        plt.close()

    def plot_sample_boxplot_bw(self, df_all):
        plt.figure(figsize=(18, 8))
        sample_order = sorted(df_all['sample_id'].unique())
        bp = sns.boxplot(data=df_all, x='sample_id', y='three_point_bt_score', order=sample_order, color='lightgray', linewidth=1.5)

        for patch in bp.patches:
            patch.set_facecolor('white')
            patch.set_edgecolor('black')
            patch.set_linewidth(1.5)

        plt.xticks(rotation=90, fontsize=8)
        plt.title('Score Distribution by Sample (B&W)', fontsize=16, pad=20)
        plt.xlabel('Sample ID', fontsize=12)
        plt.ylabel('Three-point BT Score (0-100)', fontsize=12)
        plt.ylim(0, 100)
        plt.grid(axis='y', alpha=0.3, color='gray', linestyle='--')
        plt.tight_layout()
        plt.savefig(self.output_dir / 'boxplot_by_sample_bw.png', dpi=300, bbox_inches='tight')
        plt.close()


def main():
    logger.info("=" * 70)
    logger.info("Three-point Score Processing - English Version")
    logger.info("=" * 70)

    processor = ThreePointScoreProcessor(csv_dir="信度筛选表格", output_dir="three_point_scores_output")
    processor.process_all_csvs()


if __name__ == "__main__":
    main()
