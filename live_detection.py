import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tabs.data_explorer import dark_fig
from config import DEFENCE_ACTIONS
from utils.threat import get_threat_level
from utils.alerts import send_alert_email
from utils.threat_intel import lookup_ip

def render_live_detection(groq_api_key, sender_email, app_password, receiver_email):
    """Render the Live Detection tab"""
    from groq import Groq

    if 'trained_models' not in st.session_state:
        st.info("👈 Train models first using the sidebar to use Live Detection.")
    else:
        st.subheader("🎯 Live Packet Detection Simulator")

        d_col1, d_col2 = st.columns([1, 2])
        with d_col1:
            predict_model = st.selectbox(
                "Select Model for Prediction:",
                list(st.session_state['trained_models'].keys()),
                key="pred_sel"
            )
            st.metric("🏆 Best Model", st.session_state.get('best_model', 'N/A'))

        with d_col2:
            st.info("🔍 Capture a random network packet from the test set, or upload your own CSV data to classify.")

        capture_method = st.radio("Capture Method:", ["🎲 Random Test Packet", "📤 Upload Custom CSV"], horizontal=True)
        
        trigger_capture = False
        packet_data = None
        actual_label = "Unknown"
        model_data = st.session_state['trained_models'][predict_model]

        if capture_method == "🎲 Random Test Packet":
            # Show available attack types in this model's test data
            y_test_series = model_data['y_test']
            unique_labels = y_test_series.unique()
            label_counts = y_test_series.value_counts()
            
            if len(unique_labels) <= 1:
                st.warning(f"⚠️ This model's test data only has **{unique_labels[0]}** traffic. "
                           f"To see different attack types, train on **Tuesday** or **Wednesday** datasets which contain mixed attacks.")
            else:
                with st.expander(f"📊 Available classes in test data ({len(unique_labels)} types)", expanded=False):
                    for lbl in label_counts.index:
                        count = label_counts[lbl]
                        threat = get_threat_level(lbl)
                        st.caption(f"{threat['icon']} **{lbl}** — {count:,} samples ({threat['level']})")
            
            if st.button("🎲 Capture Random Packet", use_container_width=False):
                # Stratified random sampling: pick from a random class first, then a random sample within that class
                # This ensures the user sees attack types, not just BENIGN every time
                chosen_label = np.random.choice(unique_labels)
                label_indices = y_test_series[y_test_series == chosen_label].index
                random_idx = np.random.choice(label_indices)
                
                packet_data = model_data['X_test'].loc[random_idx]
                actual_label = model_data['y_test'].loc[random_idx]
                trigger_capture = True

        else:
            uploaded_csv = st.file_uploader("Upload Packet CSV", type=['csv'])
            if uploaded_csv is not None:
                try:
                    custom_df = pd.read_csv(uploaded_csv)
                    if not custom_df.empty:
                        # Extract first row
                        first_row = custom_df.iloc[0].to_dict()
                        
                        # Match required features
                        required_features = st.session_state['features']
                        packet_dict = {f: float(first_row.get(f, 0.0)) for f in required_features}
                        packet_data = pd.Series(packet_dict)
                        
                        # Try to find a label column, otherwise Unknown
                        actual_label = "Unknown Custom"
                        for col in ['Label', 'label', ' Label']:
                            if col in first_row:
                                actual_label = first_row[col]
                                break
                                
                        if st.button("🚀 Analyze Uploaded Packet", use_container_width=False):
                            trigger_capture = True
                except Exception as e:
                    st.error(f"Error reading CSV: {e}")

        if trigger_capture and packet_data is not None:

            # Append to Attack Timeline
            import datetime
            if 'attack_timeline' not in st.session_state:
                st.session_state['attack_timeline'] = []
            
            # Get prediction for timeline
            pred_timeline = model_data['classifier'].predict([packet_data])[0]
            threat_timeline = get_threat_level(pred_timeline)
            
            # Simulate source/destination IPs and protocol for this packet
            import random
            sim_protocols = ['TCP', 'UDP', 'ICMP', 'HTTP', 'HTTPS', 'DNS']
            sim_src_ips = ['192.168.1.10', '10.0.0.5', '10.0.0.12', '172.16.0.3',
                           '45.33.32.156', '23.21.64.55', '185.220.101.42', '91.108.4.1']
            sim_protocol = random.choice(sim_protocols)
            sim_src_ip = random.choice(sim_src_ips)
            
            st.session_state['attack_timeline'].append({
                "Timestamp": datetime.datetime.now().strftime("%H:%M:%S"),
                "Prediction": pred_timeline,
                "Actual": actual_label,
                "Threat Level": threat_timeline['level'],
                "Protocol": sim_protocol,
                "Source IP": sim_src_ip
            })

            st.session_state['current_packet'] = packet_data
            st.session_state['actual_label'] = actual_label
            st.session_state['predict_model'] = predict_model
            
            # Automated Email Alert Trigger (ONLY ONCE PER CAPTURE)
            if sender_email and app_password and receiver_email:
                with st.spinner("📧 Dispatching security alert email..."):
                    success, msg = send_alert_email(
                        sender_email, 
                        app_password, 
                        receiver_email, 
                        pred_timeline, 
                        threat_timeline['level'], 
                        threat_timeline.get('risk_score', 50)
                    )
                st.session_state['email_status'] = (success, msg)
            else:
                st.session_state['email_status'] = None

        if 'current_packet' in st.session_state:
            packet = st.session_state['current_packet']
            pkt_col1, pkt_col2 = st.columns(2)

            with pkt_col1:
                st.markdown("#### 📦 Packet Header Info")
                st.dataframe(packet.rename("Value").to_frame(), use_container_width=True)

            with pkt_col2:
                st.markdown("#### 🤖 Detection Result")
                model_data = st.session_state['trained_models'][st.session_state['predict_model']]
                prediction = model_data['classifier'].predict([packet])[0]
                threat = get_threat_level(prediction)

                if threat['level'] == "Low":
                    st.success(f"{threat['icon']} STATUS: **SAFE — {prediction}**")
                elif threat['level'] in ["High", "Critical"]:
                    st.error(f"{threat['icon']} STATUS: **ATTACK DETECTED — {prediction}**")
                    st.error(f"⚠️ Threat Level: **{threat['level'].upper()}**")
                else:
                    st.warning(f"{threat['icon']} STATUS: **SUSPICIOUS — {prediction}**")
                    st.warning(f"⚡ Threat Level: **{threat['level'].upper()}**")

                # Adaptive Defence Engine Output
                action = DEFENCE_ACTIONS.get(threat["level"], "Investigate manually")
                if threat['level'] == "Low":
                    st.success(f"🛡️ **Defence Action:** {action}")
                elif threat['level'] in ["High", "Critical"]:
                    st.error(f"🛡️ **Defence Action:** {action}")
                else:
                    st.warning(f"🛡️ **Defence Action:** {action}")
                    
                # Automated Email Alert Trigger Display
                email_status = st.session_state.get('email_status')
                if email_status:
                    success, msg = email_status
                    if success:
                        st.toast("✅ Email alert dispatched to admin!")
                        st.success("📧 Alert email sent successfully.")
                    else:
                        st.warning(f"⚠️ Failed to send email: {msg}")
                elif not (sender_email and app_password and receiver_email):
                    st.caption("ℹ️ Configure Email Alert Settings in the sidebar to receive notifications.")
                
                # --- IP THREAT INTELLIGENCE LOOKUP ---
                st.markdown("---")
                st.markdown("#### 🌐 Threat Intelligence — IP Lookup")
                src_ip_input = st.text_input("Enter Source IP to investigate:", placeholder="e.g. 45.33.32.156", key="ip_lookup_input")
                if st.button("🔍 Lookup IP in Threat Database", use_container_width=False):
                    if src_ip_input.strip():
                        with st.spinner(f"Looking up {src_ip_input}..."):
                            ip_info = lookup_ip(src_ip_input.strip())
                        if ip_info:
                            if "note" in ip_info:
                                st.info(f"🔒 {ip_info['note']}")
                            else:
                                st.markdown(f"""
| Field | Value |
|---|---|
| 🌍 Country | **{ip_info.get('country', 'N/A')}** |
| 🏙️ City / Region | {ip_info.get('city', 'N/A')}, {ip_info.get('region', 'N/A')} |
| 🏢 ISP / Org | {ip_info.get('org', 'N/A')} |
| 📍 Location | {ip_info.get('loc', 'N/A')} |
""")
                        else:
                            st.error("⚠️ Could not retrieve IP info. Check your internet connection.")
                    else:
                        st.warning("⚠️ Please enter an IP address to look up.")

                # Network Risk Score Output
                risk_score = threat.get("risk_score", 50)
                if risk_score <= 30:
                    risk_color = "🟢 Safe"
                elif risk_score <= 65:
                    risk_color = "🟡 Warning"
                else:
                    risk_color = "🔴 Critical"

                st.markdown(f"#### 🌐 Network Risk Level: {risk_color}")
                st.progress(risk_score / 100.0, text=f"Risk Score: {risk_score}/100")

                # Ground Truth Comparison
                actual = st.session_state['actual_label']
                if actual not in ["Unknown", "Unknown Custom"]:
                    is_correct = prediction == actual
                    st.caption(f"Ground Truth: `{actual}` {'✅ Correct' if is_correct else '❌ Incorrect'}")
                else:
                    # For custom uploads, show the prediction as the result
                    st.caption(f"Ground Truth: N/A (Custom Upload) | Model Verdict: `{prediction}`")

                # Prediction confidence
                try:
                    if hasattr(model_data['classifier'], "predict_proba"):
                        proba = model_data['classifier'].predict_proba([packet])[0]
                        classes = model_data['classifier'].classes_
                        st.markdown("**Prediction Confidence:**")
                        for cls, prob in sorted(zip(classes, proba), key=lambda x: x[1], reverse=True)[:5]:
                            t = get_threat_level(cls)
                            bar_w = int(prob * 20)
                            bar = "█" * bar_w + "░" * (20 - bar_w)
                            st.caption(f"{t['icon']} {cls}: {bar} {prob:.1%}")
                except Exception:
                    pass

            # AI Explanation
            st.markdown("---")
            st.subheader("🧠 AI Security Analyst (Groq)")
            st.caption("Ask Groq's LLM to explain WHY this packet was flagged and what it means.")

            if st.button("🔎 Generate AI Explanation", use_container_width=False):
                if not groq_api_key:
                    st.warning("⚠️ Enter your Groq API Key in the sidebar first. [Get a free key](https://console.groq.com/keys)")
                else:
                    try:
                        client = Groq(api_key=groq_api_key)

                        # Build richer context
                        top_features_text = ""
                        feat_imp = model_data['metrics']['feature_importance']
                        if feat_imp:
                            top5 = sorted(feat_imp.items(), key=lambda x: x[1], reverse=True)[:5]
                            top_features_text = "\n".join([f"  - {k}: importance={v:.4f}, value={packet.get(k, 'N/A')}" for k, v in top5])
                        else:
                            top_features_text = "  Feature importance not available for this model type."

                        all_packet_vals = "\n".join([f"  - {k}: {v}" for k, v in packet.items()])
                        correct = prediction == st.session_state['actual_label']

                        prompt = f"""You are a senior cybersecurity analyst and educator explaining a network intrusion detection result to undergraduate students.

=== DETECTION SUMMARY ===
- ML Model Used: {st.session_state['predict_model']}
- Classification: {prediction}
- Threat Level: {threat['level']} {threat['icon']}
- Ground Truth Label: {st.session_state['actual_label']}
- Prediction Correct: {'YES ✅' if correct else 'NO ❌ (misclassification)'}

=== TOP INFLUENTIAL FEATURES ===
{top_features_text}

=== ALL PACKET FEATURE VALUES ===
{all_packet_vals}

=== YOUR TASK ===
Please provide a structured educational explanation with these sections:
1. **🔍 What Was Detected**: Briefly describe the attack type or traffic classification.
2. **📊 Key Indicators**: Point to 3-5 specific packet values that strongly indicate this classification. Explain WHY each value is suspicious or normal.
3. **⚙️ How the ML Model Decided**: Explain how the important features influenced the model's decision.
4. **🛡️ Real-World Impact**: What damage can this attack type cause?
5. **✅ Recommended Action**: What should a network security team do in response?
{'6. **❗ Why the Model Made a Mistake**: Since the prediction was incorrect, briefly explain possible reasons for the misclassification.' if not correct else ''}

Keep the language clear and educational for students. Use bullet points where appropriate."""

                        with st.spinner("🤖 Groq AI is analyzing the packet... Please wait."):
                            completion = client.chat.completions.create(
                                model="llama-3.3-70b-versatile",
                                messages=[{"role": "user", "content": prompt}],
                                temperature=0.4,
                                max_tokens=1200,
                            )
                            st.markdown("### 📝 AI Security Analysis")
                            st.markdown(completion.choices[0].message.content)

                    except Exception as e:
                        st.error(f"❌ Groq API Error: {e}")

            # --- SHAP VALUES XAI ---
            st.markdown("---")
            st.subheader("⚖️ Feature Influence (SHAP Values)")
            st.caption("Explains exactly how each feature contributed to this specific packet's prediction.")
            
            if st.button("📊 Calculate SHAP Values", use_container_width=False):
                import shap
                with st.spinner("Calculating SHAP values... (may take 5-15 seconds for KNN/MLP)"):
                    try:
                        clf = model_data['classifier']
                        core_model = clf.named_steps['clf'] if hasattr(clf, 'named_steps') else clf
                        
                        # Prepare input data and background data (both must be same scale)
                        input_df = packet.to_frame().T
                        bg_df = model_data['X_test'].iloc[:30]
                        
                        if hasattr(clf, 'named_steps') and 'scaler' in clf.named_steps:
                            scaler = clf.named_steps['scaler']
                            input_data = scaler.transform(input_df)
                            bg_data = scaler.transform(bg_df)
                        else:
                            input_data = input_df.values
                            bg_data = bg_df.values
                        
                        # Select best explainer based on model type
                        model_type = type(core_model).__name__
                        if model_type in ['RandomForestClassifier', 'DecisionTreeClassifier', 'GradientBoostingClassifier']:
                            explainer = shap.TreeExplainer(core_model)
                        else:
                            # KernelExplainer works for any model
                            explainer = shap.KernelExplainer(core_model.predict_proba, bg_data)
                        
                        shap_values = explainer.shap_values(input_data)
                        
                        # Get SHAP values for the predicted class
                        pred_class_idx = list(core_model.classes_).index(prediction)
                        if isinstance(shap_values, list):
                            sv = np.array(shap_values[pred_class_idx]).flatten()
                        elif len(np.array(shap_values).shape) == 3:
                            sv = shap_values[0, :, pred_class_idx]
                        else:
                            sv = np.array(shap_values).flatten()
                        
                        # Build chart
                        features_list = packet.index.tolist()
                        shap_dict = {features_list[i]: float(sv[i]) for i in range(min(len(features_list), len(sv)))}
                        sorted_shap = sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True)[:10]
                        
                        s_names = [x[0] for x in sorted_shap]
                        s_vals  = [float(x[1]) for x in sorted_shap]
                        colors  = ['#ff4b4b' if v > 0 else '#3fb950' for v in s_vals]
                        
                        fig, ax = dark_fig((10, 5))
                        ax.barh(s_names[::-1], s_vals[::-1], color=colors[::-1], edgecolor='#161b22')
                        ax.set_title(f"Top 10 Feature Contributions toward '{prediction}'", color='#e6edf3')
                        ax.axvline(x=0, color='#8b949e', linestyle='--')
                        st.pyplot(fig)
                        plt.close(fig)
                        st.info("💡 **Red/Positive**: Pushed the model towards this prediction. **Green/Negative**: Pulled away from it.")
                    
                    except Exception as e:
                        st.error(f"❌ SHAP Error: {e}")
                        st.info("💡 Try using **Random Forest** or **Decision Tree** for instant SHAP results.")


            # --- ATTACK TIMELINE VISUALIZATION ---
            if 'attack_timeline' in st.session_state and len(st.session_state['attack_timeline']) > 0:
                st.markdown("---")
                st.subheader("📈 SOC Dashboard: Attack Timeline Visualization")
                st.caption("A real-time history of simulated packets to create a security monitoring interface.")
                
                timeline_df = pd.DataFrame(st.session_state['attack_timeline'])
                
                # SOC Report Download Buttons
                pdf_col, csv_col = st.columns([1, 1])
                with csv_col:
                    csv = timeline_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📄 Download SOC Report (CSV)",
                        data=csv,
                        file_name="SOC_Attack_Report.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
                with pdf_col:
                    from utils.report import generate_pdf_report
                    try:
                        pdf_bytes = generate_pdf_report(st.session_state['attack_timeline'])
                        st.download_button(
                            label="📕 Download SOC Report (PDF)",
                            data=pdf_bytes,
                            file_name="SOC_Analysis_Report.pdf",
                            mime="application/pdf",
                            use_container_width=True
                        )
                    except Exception as e:
                        st.error(f"Error generating PDF: {e}")
                
                t_col1, t_col2 = st.columns([1, 1])
                
                with t_col1:
                    st.markdown("**Recent Activity Log**")
                    def style_threat(val):
                        if val == 'Critical': return 'color: #ff4b4b; font-weight: bold'
                        elif val == 'High': return 'color: #ffa421; font-weight: bold'
                        elif val == 'Medium': return 'color: #faca2b; font-weight: bold'
                        else: return 'color: #3fb950'
                    
                    log_cols = ['Timestamp', 'Source IP', 'Protocol', 'Prediction', 'Threat Level']
                    display_cols = [c for c in log_cols if c in timeline_df.columns]
                    st.dataframe(
                        timeline_df[display_cols].style.map(
                            style_threat, subset=['Threat Level']
                        ),
                        use_container_width=True,
                        hide_index=True
                    )
                
                with t_col2:
                    st.markdown("**Attack Frequency Over Time**")
                    fig, ax = dark_fig((6, 4))
                    timeline_df['TimeMin'] = timeline_df['Timestamp'].str[:5]
                    freq = timeline_df.groupby(['TimeMin', 'Prediction']).size().unstack(fill_value=0)
                    
                    if not freq.empty:
                        freq.plot(kind='line', marker='o', ax=ax, cmap='Set2', linewidth=2)
                        ax.set_xlabel('Time (HH:MM)', color='#8b949e')
                        ax.set_ylabel('Frequency', color='#8b949e')
                        ax.tick_params(colors='#8b949e', rotation=45)
                        ax.legend(facecolor='#161b22', labelcolor='#e6edf3', fontsize=8, bbox_to_anchor=(1.05, 1), loc='upper left')
                        plt.tight_layout()
                        st.pyplot(fig)
                    else:
                        st.info("Not enough data to chart. Capture more packets.")
                    plt.close(fig)
                
                # --- PROTOCOL DISTRIBUTION CHART ---
                st.markdown("---")
                st.markdown("#### 📡 Protocol Distribution")
                if 'Protocol' in timeline_df.columns:
                    proto_col1, proto_col2 = st.columns([1, 1])
                    with proto_col1:
                        fig, ax = dark_fig((5, 4))
                        protocol_counts = timeline_df['Protocol'].value_counts()
                        proto_colors = ['#58a6ff', '#3fb950', '#faca2b', '#ffa421', '#ff4b4b', '#8b949e']
                        ax.pie(protocol_counts.values, labels=protocol_counts.index,
                               autopct='%1.1f%%', startangle=90,
                               colors=proto_colors[:len(protocol_counts)],
                               textprops={'color': '#e6edf3'})
                        ax.set_title('Protocol Breakdown', color='#e6edf3')
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)
                    with proto_col2:
                        st.markdown("**Protocol Summary**")
                        proto_df = protocol_counts.reset_index()
                        proto_df.columns = ['Protocol', 'Count']
                        proto_df['Share'] = (proto_df['Count'] / proto_df['Count'].sum() * 100).round(1).astype(str) + '%'
                        st.dataframe(proto_df, use_container_width=True, hide_index=True)
                
                # --- HISTORICAL ALERT LOG ---
                st.markdown("---")
                st.markdown("#### 📋 Full Historical Alert Log")
                st.caption(f"Total detections this session: **{len(timeline_df)}**")
                attack_count = len(timeline_df[timeline_df['Threat Level'] != 'Low'])
                critical_count = len(timeline_df[timeline_df['Threat Level'] == 'Critical'])
                h1, h2, h3 = st.columns(3)
                h1.metric("📡 Total Packets", len(timeline_df))
                h2.metric("⚠️ Attacks Detected", attack_count)
                h3.metric("🚨 Critical Threats", critical_count)
                st.dataframe(timeline_df, use_container_width=True, hide_index=True)

