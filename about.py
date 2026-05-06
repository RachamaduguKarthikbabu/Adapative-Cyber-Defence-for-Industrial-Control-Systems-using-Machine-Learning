import streamlit as st

def render_about():
    """Render the About tab"""
    st.subheader("ℹ️ About This Project")
    st.markdown("""
    ### 🛡️ AI-Based Network Intrusion Detection System (AI-NIDS)

    This is a student project demonstrating how **Machine Learning** can be used to detect malicious network traffic
    using the **CICIDS-2017** dataset — a benchmark dataset used widely in cybersecurity research.

    ---
    #### 📁 Datasets Used (CICIDS-2017)
    | Day | Description |
    |-----|-------------|
    | Monday | Benign traffic only (baseline) |
    | Tuesday | FTP-Patator, SSH-Patator (brute-force) |
    | Wednesday | DoS Slowloris, Slowhttptest, Hulk, GoldenEye, Heartbleed |
    | Thursday Morning | Web Attacks: Brute Force, XSS, SQL Injection |
    | Thursday Afternoon | Infiltration |
    | Friday Morning | Botnet, DDoS LOIT |
    | Friday Afternoon (Port Scan) | Port Scan attack |
    | Friday Afternoon (DDoS) | DDoS attack |

    ---
    #### 🤖 ML Algorithms Available
    | Algorithm | Best For |
    |-----------|----------|
    | Random Forest | General-purpose, robust, interpretable |
    | Decision Tree | Simple, fast, highly interpretable |
    | Gradient Boosting | High accuracy on tabular data |
    | K-Nearest Neighbors | Simple instance-based learning |
    | Logistic Regression | Baseline linear classifier |
    | Neural Network (MLP) | Complex non-linear patterns |

    ---
    #### 📊 Evaluation Metrics Explained
    - **Accuracy** — % of all samples classified correctly
    - **Precision** — Of predicted attacks, how many were real attacks?
    - **Recall** — Of all real attacks, how many were caught?
    - **F1-Score** — Harmonic mean of Precision and Recall (best overall metric)
    - **Confusion Matrix** — Visual breakdown of TP, FP, FN, TN per class
    - **ROC/AUC** — Plots True Positive Rate vs False Positive Rate; AUC = 1.0 is perfect

    ---
    #### 🔬 Technology Stack
    `Python` · `Streamlit` · `scikit-learn` · `pandas` · `numpy` · `matplotlib` · `seaborn` · `Groq (LLaMA-3.3-70B)`

    ---
    #### 🎓 Student Project
    *Powered by Streamlit & Groq AI*
    """)
