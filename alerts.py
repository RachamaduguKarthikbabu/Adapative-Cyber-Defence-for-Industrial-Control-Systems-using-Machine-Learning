import pandas as pd
from config import DEFENCE_ACTIONS

def send_alert_email(sender, password, receiver, attack_type, threat_level, risk_score):
    """Send an email alert using SMTP (Gmail)"""
    import smtplib
    from email.message import EmailMessage

    msg = EmailMessage()
    is_test = attack_type == "TEST_CONNECTION"
    
    msg.set_content(f"""
    {'🔔 TEST CONNECTION SUCCESSFUL 🔔' if is_test else '🚨 AI-NIDS ATTACK ALERT 🚨'}
    
    The AI-Based Network Intrusion Detection System has {'verified the email connection.' if is_test else 'detected malicious traffic.'}
    
    Details:
    - {'Connection Status' if is_test else 'Attack Detected'}: {attack_type}
    - Threat Level: {threat_level}
    - Network Risk Score: {risk_score}/100
    - Action Taken: {DEFENCE_ACTIONS.get(threat_level, "Investigate manually")}
    
    Please log in to the dashboard immediately to review the full details and the AI Security Analysis.
    
    Timestamp: {pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")}
    """)

    msg['Subject'] = f"{'🧪 TEST' if is_test else '🚨 URGENT'}: {threat_level.upper()} {'Connection' if is_test else 'Threat Detected'} ({attack_type})"
    msg['From'] = sender
    msg['To'] = receiver

    try:
        # Connect to Gmail SMTP server
        server = smtplib.SMTP_SSL('smtp.gmail.com', 465)
        server.login(sender, password)
        server.send_message(msg)
        server.quit()
        return True, "Email sent successfully."
    except Exception as e:
        return False, str(e)
