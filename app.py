import streamlit as st
import pandas as pd
import pickle
from config import DATASETS, ALGORITHMS
from utils.data import load_data, get_available_features
from utils.model import train_single_model
from utils.threat import get_threat_level
from tabs.data_explorer import render_data_explorer
from tabs.model_evaluation import render_model_evaluation
from tabs.live_detection import render_live_detection
from tabs.about import render_about

# --- PAGE SETUP ---
st.set_page_config(
    page_title="AI-NIDS | Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* Global */
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: #0d1117; color: #e6edf3; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #161b22 0%, #0d1117 100%);
    border-right: 1px solid #30363d;
}
[data-testid="stSidebar"] .stMarkdown h3 { color: #58a6ff; }

/* Header gradient */
.nids-header {
    background: linear-gradient(135deg, #1a1f2e 0%, #0f3460 50%, #16213e 100%);
    border: 1px solid #30363d;
    border-radius: 16px;
    padding: 28px 36px;
    margin-bottom: 24px;
    box-shadow: 0 4px 24px rgba(88,166,255,0.08);
}
.nids-header h1 { color: #58a6ff; font-size: 2.2rem; font-weight: 700; margin: 0; }
.nids-header p  { color: #8b949e; font-size: 1rem; margin: 8px 0 0; }

/* Metric cards */
[data-testid="metric-container"] {
    background: linear-gradient(135deg, #161b22, #1c2333);
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 16px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.3);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="metric-container"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(88,166,255,0.15);
}
[data-testid="stMetricValue"] { color: #58a6ff !important; font-weight: 700; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: #161b22;
    border-radius: 10px;
    border: 1px solid #30363d;
    gap: 4px;
    padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    color: #8b949e;
    border-radius: 8px;
    font-weight: 500;
    padding: 8px 20px;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #1f6feb, #388bfd) !important;
    color: #fff !important;
}

/* Dataframes */
[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #1f6feb, #388bfd);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    padding: 10px 24px;
    transition: all 0.2s ease;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 15px rgba(88,166,255,0.4);
    background: linear-gradient(135deg, #388bfd, #58a6ff);
}

/* Alerts / info boxes */
.stAlert { border-radius: 10px; }
.stSuccess { background: rgba(56,139,82,0.15) !important; border: 1px solid #238636 !important; }
.stError   { background: rgba(248,81,73,0.15) !important; border: 1px solid #da3633 !important; }
.stWarning { background: rgba(187,128,9,0.15)  !important; border: 1px solid #9e6a03 !important; }
.stInfo    { background: rgba(31,111,235,0.15)  !important; border: 1px solid #1f6feb !important; }

/* Plots */
.stPlotlyChart, .element-container img { border-radius: 10px; }
</style>
""", unsafe_allow_html=True)

# --- HERO HEADER ---
st.markdown("""
<div class="nids-header">
    <h1>🛡️ AI-Based Network Intrusion Detection System</h1>
    <p>
        Uses <strong>Machine Learning</strong> to detect network attacks and <strong>Groq AI</strong> to explain traffic packets.<br>
        Select a dataset, choose ML algorithms, and explore the results across interactive tabs.
    </p>
</div>
""", unsafe_allow_html=True)


# --- SIDEBAR: SETTINGS ---
st.sidebar.header("1. Settings")
groq_api_key = st.sidebar.text_input("Groq API Key (starts with gsk_)", type="password")
st.sidebar.caption("[Get a free key here](https://console.groq.com/keys)")

st.sidebar.subheader("Email Alert Settings (Optional)")
sender_email = st.sidebar.text_input("Sender Email (e.g., Gmail)")
app_password = st.sidebar.text_input("App Password", type="password")
receiver_email = st.sidebar.text_input("Receiver Email")
st.sidebar.caption("Leave blank if you don't want email alerts.")

if st.sidebar.button("📧 Test Email Connection", use_container_width=True):
    if sender_email and app_password and receiver_email:
        from utils.alerts import send_alert_email
        with st.sidebar:
            with st.spinner("Sending test email..."):
                success, msg = send_alert_email(
                    sender_email, app_password, receiver_email, 
                    "TEST_CONNECTION", "Low", 10
                )
                if success:
                    st.success("✅ Test email sent! Check your inbox.")
                else:
                    st.error(f"❌ Failed: {msg}")
    else:
        st.sidebar.error("Fill in all 3 email boxes first.")

st.sidebar.header("2. Dataset Selection")
selected_dataset = st.sidebar.selectbox(
    "Choose Dataset",
    options=list(DATASETS.keys()),
    format_func=lambda x: DATASETS[x],
    index=0
)

st.sidebar.header("3. Algorithm Selection")
selected_algorithms = st.sidebar.multiselect(
    "Choose ML Algorithms (select multiple to compare)",
    options=list(ALGORITHMS.keys()),
    default=["Random Forest"]
)

# Algorithm-specific parameters
st.sidebar.header("4. Model Parameters")
n_estimators_rf, max_depth_rf = 10, 10
max_depth_dt = 10
n_estimators_gb, max_depth_gb, learning_rate_gb = 10, 5, 0.1
n_neighbors_knn = 5
max_iter_lr = 200
hidden_layer_size, mlp_layers, max_iter_mlp = 100, 1, 100

if "Random Forest" in selected_algorithms:
    st.sidebar.subheader("Random Forest")
    n_estimators_rf = st.sidebar.slider("RF: Number of Trees", 5, 50, 10, key="rf_trees")
    max_depth_rf = st.sidebar.slider("RF: Max Depth", 5, 30, 10, key="rf_depth")

if "Decision Tree" in selected_algorithms:
    st.sidebar.subheader("Decision Tree")
    max_depth_dt = st.sidebar.slider("DT: Max Depth", 5, 30, 10, key="dt_depth")

if "Gradient Boosting" in selected_algorithms:
    st.sidebar.subheader("Gradient Boosting")
    n_estimators_gb = st.sidebar.slider("GB: Number of Estimators", 5, 50, 10, key="gb_est")
    max_depth_gb = st.sidebar.slider("GB: Max Depth", 3, 15, 5, key="gb_depth")
    learning_rate_gb = st.sidebar.slider("GB: Learning Rate", 0.01, 0.5, 0.1, key="gb_lr")

if "K-Nearest Neighbors" in selected_algorithms:
    st.sidebar.subheader("K-Nearest Neighbors")
    n_neighbors_knn = st.sidebar.slider("KNN: Neighbors (k)", 1, 20, 5, key="knn_k")

if "Logistic Regression" in selected_algorithms:
    st.sidebar.subheader("Logistic Regression")
    max_iter_lr = st.sidebar.slider("LR: Max Iterations", 100, 1000, 200, step=100, key="lr_iter")

if "Neural Network (MLP)" in selected_algorithms:
    st.sidebar.subheader("Neural Network (MLP)")
    hidden_layer_size = st.sidebar.slider("MLP: Neurons per Layer", 32, 256, 100, step=32, key="mlp_neurons")
    mlp_layers = st.sidebar.slider("MLP: Hidden Layers", 1, 3, 1, key="mlp_layers")
    max_iter_mlp = st.sidebar.slider("MLP: Max Iterations", 50, 300, 100, step=50, key="mlp_iter")


# --- MAIN APP LOGIC ---

# Load the selected dataset
with st.spinner(f"Loading {DATASETS[selected_dataset]}..."):
    df = load_data(selected_dataset)

if df is None:
    st.error(f"❌ File '{selected_dataset}' not found. Make sure all CSV files are in the same folder as app.py.")
    st.stop()

# Display dataset info
st.sidebar.success(f"✅ Loaded: {len(df):,} rows, {len(df.columns)} columns")

# Show label distribution with threat levels
if 'Label' in df.columns:
    label_dist = df['Label'].value_counts()
    st.sidebar.markdown("**Attack Distribution:**")
    for label, count in label_dist.items():
        threat = get_threat_level(label)
        st.sidebar.caption(f"{threat['icon']} {label}: {count:,} ({threat['level']})")

# Get available features
features = get_available_features(df)

# Training button
train_button = st.sidebar.button("🚀 Train Models Now", use_container_width=True)

if train_button:
    if not selected_algorithms:
        st.error("Please select at least one algorithm from the sidebar.")
    else:
        with st.spinner("Training models... This may take a moment ⏳"):
            trained_models = {}
            all_metrics = []

            for algo in selected_algorithms:
                params = {}
                if algo == "Random Forest":
                    params = {'n_estimators': n_estimators_rf, 'max_depth': max_depth_rf}
                elif algo == "Decision Tree":
                    params = {'max_depth': max_depth_dt}
                elif algo == "Gradient Boosting":
                    params = {'n_estimators': n_estimators_gb, 'max_depth': max_depth_gb, 'learning_rate': learning_rate_gb}
                elif algo == "K-Nearest Neighbors":
                    params = {'n_neighbors': n_neighbors_knn}
                elif algo == "Logistic Regression":
                    params = {'max_iter': max_iter_lr}
                elif algo == "Neural Network (MLP)":
                    params = {'hidden_layer_size': hidden_layer_size, 'mlp_layers': mlp_layers, 'max_iter': max_iter_mlp}

                clf, metrics = train_single_model(df, algo, features, params)
                
                if clf is None and "error" in metrics:
                    st.error(f"❌ {algo}: {metrics['error']}")
                    continue
                
                if clf:
                    trained_models[algo] = {
                        'classifier': clf,
                        'metrics': metrics,
                        'X_test': metrics['X_test'],
                        'y_test': metrics['y_test'],
                    }
                    all_metrics.append({
                        'Algorithm': algo,
                        'Accuracy': metrics['accuracy'],
                        'Precision': metrics['precision'],
                        'Recall': metrics['recall'],
                        'F1-Score': metrics['f1_score']
                    })

            if trained_models:
                st.session_state['trained_models'] = trained_models
                st.session_state['all_metrics'] = all_metrics
                st.session_state['selected_dataset'] = DATASETS[selected_dataset]
                st.session_state['features'] = features

                best_algo = max(all_metrics, key=lambda x: x['F1-Score'])
                st.session_state['best_model'] = best_algo['Algorithm']

                st.sidebar.success(
                    f"✅ Training Complete!\n\n"
                    f"🏆 Best: **{best_algo['Algorithm']}**\n"
                    f"F1: {best_algo['F1-Score']:.2%}"
                )

# ======================================================================
# MODEL MANAGEMENT (SAVE/LOAD)
# ======================================================================
st.sidebar.markdown("---")
st.sidebar.header("5. Model Management")

# Upload Model
uploaded_model = st.sidebar.file_uploader("Load Saved Model (.pkl)", type="pkl")
if uploaded_model is not None:
    try:
        saved_data = pickle.load(uploaded_model)
        st.session_state['trained_models'] = saved_data['trained_models']
        st.session_state['all_metrics'] = saved_data['all_metrics']
        st.session_state['selected_dataset'] = saved_data['selected_dataset']
        st.session_state['features'] = saved_data['features']
        st.session_state['best_model'] = saved_data['best_model']
        st.sidebar.success(f"✅ Loaded model trained on {saved_data['selected_dataset']}")
    except Exception as e:
        st.sidebar.error(f"Error loading model: {e}")

# Download Model
if 'trained_models' in st.session_state:
    save_data = {
        'trained_models': st.session_state['trained_models'],
        'all_metrics': st.session_state['all_metrics'],
        'selected_dataset': st.session_state['selected_dataset'],
        'features': st.session_state['features'],
        'best_model': st.session_state['best_model']
    }
    model_bytes = pickle.dumps(save_data)
    
    st.sidebar.download_button(
        label="💾 Download Current Models",
        data=model_bytes,
        file_name="ainids_models.pkl",
        mime="application/octet-stream",
        use_container_width=True
    )

# ======================================================================
# TABS RENDERING
# ======================================================================
tab_explore, tab_train, tab_detect, tab_about = st.tabs([
    "📊 Data Explorer",
    "🤖 Model Training & Evaluation",
    "🎯 Live Detection",
    "ℹ️ About"
])

with tab_explore:
    render_data_explorer(df, features, selected_dataset)

with tab_train:
    render_model_evaluation(features)

with tab_detect:
    render_live_detection(groq_api_key, sender_email, app_password, receiver_email)

with tab_about:
    render_about()

# --- FOOTER ---
st.markdown("---")
st.caption("🎓 AI-NIDS Student Project | Network Intrusion Detection System | Powered by Streamlit & Groq AI")
