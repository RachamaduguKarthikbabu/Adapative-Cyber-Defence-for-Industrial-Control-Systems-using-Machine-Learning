from config import THREAT_LEVELS

def get_threat_level(label):
    """Map attack label to threat level"""
    label_str = str(label).upper()
    
    for threat_key, threat_info in THREAT_LEVELS.items():
        if threat_key.upper() in label_str:
            return threat_info
    
    # Fallback for unknown attacks
    return {"level": "UNKNOWN", "color": "gray", "icon": "❓", "risk_score": 50}
