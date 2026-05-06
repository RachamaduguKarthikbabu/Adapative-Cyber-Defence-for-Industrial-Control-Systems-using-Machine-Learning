import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tabs.data_explorer import PALETTE, dark_fig

def render_model_evaluation(features):
    """Render the Model Training & Evaluation tab"""
    if 'trained_models' not in st.session_state:
        st.info("👈 Configure settings in the sidebar and click **🚀 Train Models Now** to begin.")
        # Show selected features while waiting
        st.markdown(f"**Selected features ({len(features)}):** " + ", ".join(features))
    else:
        # --- Summary metrics row ---
        st.success(f"🏆 Best Model: **{st.session_state['best_model']}** (highest F1-Score) — Dataset: *{st.session_state['selected_dataset']}*")

        metrics_df = pd.DataFrame(st.session_state['all_metrics'])

        m_cols = st.columns(len(st.session_state['all_metrics']))
        for i, row in metrics_df.iterrows():
            m_cols[i].metric(row['Algorithm'], f"F1: {row['F1-Score']:.2%}", f"Acc: {row['Accuracy']:.2%}")

        st.markdown("---")

        # --- Performance comparison table ---
        st.subheader("📋 Performance Comparison Table")
        def highlight_best(s):
            return ['background-color: rgba(88,166,255,0.2); color: #58a6ff; font-weight: bold'
                    if i == metrics_df['F1-Score'].idxmax() else '' for i in range(len(s))]

        st.dataframe(
            metrics_df.style
                .format({'Accuracy': '{:.2%}', 'Precision': '{:.2%}', 'Recall': '{:.2%}', 'F1-Score': '{:.2%}'})
                .apply(highlight_best),
            use_container_width=True
        )

        # --- Bar charts ---
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            st.subheader("📊 Accuracy Comparison")
            fig, ax = dark_fig((7, 4))
            algos = metrics_df['Algorithm'].tolist()
            accs = metrics_df['Accuracy'].tolist()
            bars = ax.bar(algos, accs, color=PALETTE[:len(algos)], width=0.5, edgecolor='#0d1117')
            ax.set_ylim(0, 1.1)
            ax.set_ylabel('Accuracy', color='#8b949e')
            ax.set_xticklabels(algos, rotation=20, ha='right', fontsize=8)
            for bar, acc in zip(bars, accs):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, f'{acc:.2%}',
                        ha='center', va='bottom', color='#e6edf3', fontsize=8)
            st.pyplot(fig)
            plt.close(fig)

        with chart_col2:
            st.subheader("📊 Precision / Recall / F1")
            fig, ax = dark_fig((7, 4))
            x = np.arange(len(algos))
            w = 0.22
            ax.bar(x - w, metrics_df['Precision'], w, label='Precision', color='#58a6ff', edgecolor='#0d1117')
            ax.bar(x,     metrics_df['Recall'],    w, label='Recall',    color='#3fb950', edgecolor='#0d1117')
            ax.bar(x + w, metrics_df['F1-Score'],  w, label='F1-Score',  color='#f78166', edgecolor='#0d1117')
            ax.set_xticks(x)
            ax.set_xticklabels(algos, rotation=20, ha='right', fontsize=8)
            ax.set_ylim(0, 1.15)
            ax.legend(facecolor='#161b22', labelcolor='#e6edf3', fontsize=8)
            st.pyplot(fig)
            plt.close(fig)

        st.markdown("---")

        # --- Confusion Matrix ---
        st.subheader("🔲 Confusion Matrix")
        cm_model = st.selectbox("Select model for Confusion Matrix:", list(st.session_state['trained_models'].keys()), key="cm_sel")

        if cm_model:
            from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
            model_data = st.session_state['trained_models'][cm_model]
            clf = model_data['classifier']
            X_test = model_data['X_test']
            y_test = model_data['y_test']
            y_pred_cm = clf.predict(X_test)
            labels_cm = sorted(y_test.unique())

            cm = confusion_matrix(y_test, y_pred_cm, labels=labels_cm)
            fig, ax = plt.subplots(figsize=(max(6, len(labels_cm) * 1.2), max(5, len(labels_cm))))
            fig.patch.set_facecolor('#0d1117')
            ax.set_facecolor('#161b22')
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels_cm)
            disp.plot(ax=ax, cmap='Blues', colorbar=True, xticks_rotation='vertical')
            ax.set_title(f"Confusion Matrix — {cm_model}", color='#e6edf3', fontsize=12, pad=12)
            ax.tick_params(colors='#8b949e', labelsize=8)
            ax.xaxis.label.set_color('#8b949e')
            ax.yaxis.label.set_color('#8b949e')
            disp.im_.set_clim(0, cm.max())
            st.pyplot(fig)
            plt.close(fig)
            st.info("💡 Rows = Actual labels | Columns = Predicted labels. High diagonal values = good predictions.")

        st.markdown("---")

        # --- ROC / AUC Curves ---
        st.subheader("📈 ROC / AUC Curves")
        roc_model = st.selectbox("Select model for ROC Curves:", list(st.session_state['trained_models'].keys()), key="roc_sel")

        if roc_model:
            from sklearn.metrics import roc_curve, auc
            from sklearn.preprocessing import label_binarize

            model_data = st.session_state['trained_models'][roc_model]
            clf_roc = model_data['classifier']
            X_test_roc = model_data['X_test']
            y_test_roc = model_data['y_test']
            labels_roc = sorted(y_test_roc.unique())

            try:
                n_classes = len(labels_roc)
                if not hasattr(clf_roc, "predict_proba"):
                    st.warning("⚠️ ROC curves require predict_proba. This model does not support it.")
                elif n_classes < 2:
                    st.warning("⚠️ ROC curves require at least 2 classes in the test data. Try a dataset with attacks (e.g., Tuesday or Wednesday).")
                else:
                    y_score = clf_roc.predict_proba(X_test_roc)
                    
                    fig, ax = dark_fig((10, 6))
                    
                    if n_classes == 2:
                        # Binary classification: plot single ROC for positive class
                        # predict_proba returns (n, 2) for binary, use column index 1 (positive class)
                        pos_label_idx = 1  # index of positive/attack class
                        pos_label = labels_roc[pos_label_idx]
                        y_true_binary = (y_test_roc == pos_label).astype(int)
                        
                        fpr, tpr, _ = roc_curve(y_true_binary, y_score[:, pos_label_idx])
                        roc_auc = auc(fpr, tpr)
                        ax.plot(fpr, tpr, lw=2, color=PALETTE[0],
                                label=f"{pos_label} vs {labels_roc[0]} (AUC = {roc_auc:.3f})")
                        
                        # Also plot for negative class
                        fpr0, tpr0, _ = roc_curve(1 - y_true_binary, y_score[:, 0])
                        roc_auc0 = auc(fpr0, tpr0)
                        ax.plot(fpr0, tpr0, lw=2, color=PALETTE[1],
                                label=f"{labels_roc[0]} vs {pos_label} (AUC = {roc_auc0:.3f})")
                    else:
                        # Multi-class: One-vs-Rest ROC for each class
                        for i, label in enumerate(labels_roc):
                            y_true_ovr = (y_test_roc == label).astype(int)
                            
                            if i < y_score.shape[1]:
                                fpr, tpr, _ = roc_curve(y_true_ovr, y_score[:, i])
                                roc_auc = auc(fpr, tpr)
                                ax.plot(fpr, tpr, lw=2, color=PALETTE[i % len(PALETTE)],
                                        label=f"{label} (AUC = {roc_auc:.3f})")
                    
                    ax.plot([0, 1], [0, 1], 'k--', lw=1, color='#444d56')
                    ax.set_xlim([0.0, 1.0])
                    ax.set_ylim([0.0, 1.05])
                    ax.set_xlabel('False Positive Rate')
                    ax.set_ylabel('True Positive Rate')
                    ax.set_title(f'ROC Curves (One-vs-Rest) — {roc_model}', color='#e6edf3')
                    ax.legend(loc='lower right', facecolor='#161b22', labelcolor='#e6edf3', fontsize=8)
                    st.pyplot(fig)
                    plt.close(fig)
                    st.info("💡 AUC closer to 1.0 = excellent discrimination. AUC = 0.5 (dashed line) = random guessing.")

            except Exception as e:
                st.warning(f"⚠️ ROC curves not available for this model: {e}")

        st.markdown("---")

        # --- Feature Importance (XAI) ---
        st.subheader("🧠 Feature Importance (Explainable AI)")
        imp_model = st.selectbox("Select model for Feature Importance:", list(st.session_state['trained_models'].keys()), key="imp_sel")

        if imp_model:
            feat_imp = st.session_state['trained_models'][imp_model]['metrics']['feature_importance']
            if feat_imp:
                sorted_feat = sorted(feat_imp.items(), key=lambda x: x[1], reverse=True)[:10]
                feat_names = [f[0] for f in sorted_feat]
                feat_values = [f[1] for f in sorted_feat]

                fig, ax = dark_fig((10, 5))
                colors_fi = PALETTE[:len(feat_names)]
                bars = ax.barh(feat_names, feat_values, color=colors_fi[::-1], edgecolor='#0d1117')
                ax.set_xlabel('Importance Score')
                ax.set_title(f'Top 10 Feature Importances — {imp_model}', color='#e6edf3')
                ax.invert_yaxis()
                for bar, val in zip(bars, feat_values):
                    ax.text(val + 0.001, bar.get_y() + bar.get_height()/2,
                            f'{val:.4f}', va='center', color='#8b949e', fontsize=8)
                st.pyplot(fig)
                plt.close(fig)
                st.info("💡 **Feature Impact**: Features with higher scores have the greatest impact on predictions.")
            else:
                st.warning(f"Native feature importance is not available for {imp_model}.")
                if st.button(f"🔍 Calculate Permutation Importance for {imp_model}", key="calc_perm"):
                    from sklearn.inspection import permutation_importance
                    with st.spinner("Calculating permutation importance (this may take a minute)..."):
                        model_data = st.session_state['trained_models'][imp_model]
                        r = permutation_importance(
                            model_data['classifier'], 
                            model_data['X_test'], 
                            model_data['y_test'],
                            n_repeats=5, 
                            random_state=42
                        )
                        perm_imp = dict(zip(model_data['features'], r.importances_mean))
                        st.session_state['trained_models'][imp_model]['metrics']['feature_importance'] = perm_imp
                        st.rerun()
