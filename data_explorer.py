import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from config import DATASETS

# --- DARK MATPLOTLIB STYLE HELPER ---
def dark_fig(figsize=(10, 5)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#161b22')
    ax.tick_params(colors='#8b949e')
    ax.xaxis.label.set_color('#8b949e')
    ax.yaxis.label.set_color('#8b949e')
    ax.title.set_color('#e6edf3')
    for spine in ax.spines.values():
        spine.set_edgecolor('#30363d')
    return fig, ax

PALETTE = ['#58a6ff', '#3fb950', '#f78166', '#d2a8ff', '#ffa657', '#79c0ff']

def render_data_explorer(df, features, selected_dataset):
    """Render the Data Explorer tab"""
    st.subheader(f"📂 Exploring: {DATASETS[selected_dataset]}")

    # Summary metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Samples", f"{len(df):,}")
    m2.metric("Features", len(df.columns) - 1)
    m3.metric("Selected Features", len(features))
    if 'Label' in df.columns:
        m4.metric("Attack Classes", df['Label'].nunique())

    st.markdown("---")
    col_left, col_right = st.columns(2)

    # --- Label distribution donut ---
    with col_left:
        st.markdown("#### 🍩 Traffic Label Distribution")
        if 'Label' in df.columns:
            label_counts = df['Label'].value_counts()
            colors_pie = PALETTE[:len(label_counts)]
            fig, ax = plt.subplots(figsize=(6, 5))
            fig.patch.set_facecolor('#0d1117')
            ax.set_facecolor('#0d1117')
            wedges, texts, autotexts = ax.pie(
                label_counts.values,
                labels=label_counts.index,
                autopct='%1.1f%%',
                colors=colors_pie,
                startangle=140,
                wedgeprops=dict(width=0.55, edgecolor='#0d1117'),
                textprops=dict(color='#e6edf3', fontsize=9)
            )
            for at in autotexts:
                at.set_color('#0d1117')
                at.set_fontsize(8)
            ax.set_title("Label Distribution", color='#e6edf3', pad=10)
            st.pyplot(fig)
            plt.close(fig)

    # --- Feature statistics ---
    with col_right:
        st.markdown("#### 📋 Dataset Statistics")
        st.dataframe(
            df[features].describe().T.style.format("{:.2f}").background_gradient(cmap='Blues'),
            use_container_width=True,
            height=320
        )

    # --- Feature correlation heatmap ---
    st.markdown("#### 🔥 Feature Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#161b22')
    corr_data = df[features].corr()
    mask = np.triu(np.ones_like(corr_data, dtype=bool))
    sns.heatmap(
        corr_data, mask=mask, annot=False, cmap='coolwarm',
        ax=ax, linewidths=0.3, linecolor='#0d1117',
        cbar_kws={'shrink': 0.8}
    )
    ax.set_title("Feature Correlation Matrix", color='#e6edf3', fontsize=13)
    ax.tick_params(colors='#8b949e', labelsize=8)
    st.pyplot(fig)
    plt.close(fig)

    # --- Feature distributions grid ---
    st.markdown("#### 📈 Feature Value Distributions (Top 6)")
    top6 = features[:6]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    fig.patch.set_facecolor('#0d1117')
    for idx, (feat, ax) in enumerate(zip(top6, axes.flatten())):
        ax.set_facecolor('#161b22')
        if 'Label' in df.columns:
            for i, lbl in enumerate(df['Label'].unique()[:5]):  # plot up to 5 classes
                subset = df[df['Label'] == lbl][feat]
                ax.hist(subset.clip(upper=subset.quantile(0.99)), bins=30,
                        alpha=0.6, color=PALETTE[i % len(PALETTE)], label=lbl, density=True)
        ax.set_title(feat, color='#e6edf3', fontsize=9)
        ax.tick_params(colors='#8b949e', labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor('#30363d')
        if idx == 0:
            ax.legend(fontsize=7, facecolor='#161b22', labelcolor='#e6edf3')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
