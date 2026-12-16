import os
import pandas as pd
from scipy.stats import spearmanr, pearsonr, kendalltau, wilcoxon
from sklearn.metrics import cohen_kappa_score


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    detailed_path = os.path.join(base_dir, 'human_eval_detailed_results.csv')
    df = pd.read_csv(detailed_path)

    def summarize_subset(sub_df: pd.DataFrame, label: str):
        r1 = sub_df['r1'].to_numpy()
        r2 = sub_df['r2'].to_numpy()
        mean_h = sub_df['mean_score'].to_numpy()
        bert = sub_df['bertscore_f1'].to_numpy()

        k_unw = cohen_kappa_score(r1, r2)
        k_lin = cohen_kappa_score(r1, r2, weights='linear')
        k_quad = cohen_kappa_score(r1, r2, weights='quadratic')
        exact = (r1 == r2).mean() * 100
        adj = (abs(r1 - r2) <= 1).mean() * 100
        rs, ps = spearmanr(mean_h, bert)
        rp, pp = pearsonr(mean_h, bert)
        kt, pk = kendalltau(mean_h, bert)

        all_ratings = pd.concat([sub_df['r1'], sub_df['r2']])
        d1, d2, d3 = (all_ratings == 1).sum(), (all_ratings == 2).sum(), (all_ratings == 3).sum()

        print(f'=== {label} (N={len(sub_df)}) ===')
        print(f'  Mean Human Score (1-3): {mean_h.mean():.3f} +/- {mean_h.std(ddof=1):.3f}')
        print(f'  Score Dist (1/2/3):     {d1}/{d2}/{d3}')
        print(f'  Mean BERTScore F1:      {bert.mean() * 100:.2f}%')
        print(f'  Cohen Kappa (unw/lin/quad): {k_unw:.4f} / {k_lin:.4f} / {k_quad:.4f}')
        print(f'  Agreement (Exact / Adj+-1): {exact:.2f}% / {adj:.2f}%')
        print(f'  Spearman r_s: {rs:.4f} (p={ps:.4e})')
        print(f'  Pearson r:    {rp:.4f} (p={pp:.4e})')
        print(f'  Kendall tau:  {kt:.4f} (p={pk:.4e})\n')

    summarize_subset(df, 'Overall')
    for model_name in ['GPT-5-mini', 'Maistros-8B']:
        summarize_subset(df[df['model'] == model_name], model_name)

    # Paired Wilcoxon test across the 50 matched questions
    g = df[df['model'] == 'GPT-5-mini'].sort_values('pair_id')['mean_score'].to_numpy()
    m = df[df['model'] == 'Maistros-8B'].sort_values('pair_id')['mean_score'].to_numpy()
    stat, p_val = wilcoxon(g, m)
    wins = int((g > m).sum())
    ties = int((g == m).sum())
    losses = int((g < m).sum())
    print(f'Paired Wilcoxon (GPT-5-mini vs Maistros-8B): W={stat:.2f}, p={p_val:.4e}')
    print(f'Win / Tie / Loss (GPT-5-mini / Tie / Maistros-8B): {wins} / {ties} / {losses}\n')

    # BERTScore F1 by Mean Human Score
    grouped = df.groupby('mean_score')['bertscore_f1'].agg(['count', 'mean', 'std', 'median'])
    grouped['mean'] = (grouped['mean'] * 100).round(2)
    grouped['std'] = (grouped['std'] * 100).round(2)
    grouped['median'] = (grouped['median'] * 100).round(2)
    print('=== BERTScore F1 (%) by Mean Human Score ===')
    print(grouped.to_string())


if __name__ == '__main__':
    main()
