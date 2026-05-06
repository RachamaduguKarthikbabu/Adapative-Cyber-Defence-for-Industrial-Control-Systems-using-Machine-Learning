from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

# Available datasets
DATASETS = {
    "Monday-WorkingHours.pcap_ISCX.csv": "Normal Traffic (Monday)",
    "Tuesday-WorkingHours.pcap_ISCX.csv": "Mixed Attacks (Tuesday)",
    "Wednesday-workingHours.pcap_ISCX.csv": "Mixed Attacks (Wednesday)",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv": "Web Attacks (Thursday Morning)",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv": "Infiltration (Thursday Afternoon)",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv": "Normal Traffic (Friday Morning)",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv": "Port Scan Attack (Friday Afternoon)",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv": "DDoS Attack (Friday Afternoon)",
}

# Available ML algorithms
ALGORITHMS = {
    "Random Forest": RandomForestClassifier,
    "Decision Tree": DecisionTreeClassifier,
    "Gradient Boosting": GradientBoostingClassifier,
    "K-Nearest Neighbors": KNeighborsClassifier,
    "Logistic Regression": LogisticRegression,
    "Neural Network (MLP)": MLPClassifier,
}

# Threat level mapping for common attack types (covers ALL CICIDS-2017 labels)
THREAT_LEVELS = {
    "BENIGN": {"level": "Low", "color": "green", "icon": "✅", "risk_score": 10},
    "Normal": {"level": "Low", "color": "green", "icon": "✅", "risk_score": 10},
    # DDoS
    "DDoS": {"level": "Critical", "color": "red", "icon": "🚨", "risk_score": 95},
    # DoS variants
    "DoS Hulk": {"level": "High", "color": "orange", "icon": "⚠️", "risk_score": 75},
    "DoS GoldenEye": {"level": "High", "color": "orange", "icon": "⚠️", "risk_score": 70},
    "DoS slowloris": {"level": "High", "color": "orange", "icon": "⚠️", "risk_score": 70},
    "DoS Slowhttptest": {"level": "High", "color": "orange", "icon": "⚠️", "risk_score": 70},
    "DoS": {"level": "High", "color": "orange", "icon": "⚠️", "risk_score": 70},
    # Heartbleed
    "Heartbleed": {"level": "Critical", "color": "red", "icon": "🚨", "risk_score": 90},
    # Brute Force variants
    "FTP-Patator": {"level": "High", "color": "orange", "icon": "⚠️", "risk_score": 80},
    "SSH-Patator": {"level": "High", "color": "orange", "icon": "⚠️", "risk_score": 80},
    "BruteForce": {"level": "High", "color": "orange", "icon": "⚠️", "risk_score": 80},
    # Port Scan
    "PortScan": {"level": "Medium", "color": "yellow", "icon": "⚡", "risk_score": 45},
    # Web Attack variants
    "Web Attack": {"level": "Medium", "color": "yellow", "icon": "⚡", "risk_score": 60},
    "WebAttack": {"level": "Medium", "color": "yellow", "icon": "⚡", "risk_score": 60},
    # Infiltration
    "Infiltration": {"level": "High", "color": "orange", "icon": "⚠️", "risk_score": 85},
    # Bot
    "Bot": {"level": "High", "color": "orange", "icon": "⚠️", "risk_score": 75},
}


# Adaptive Defence Action Engine
DEFENCE_ACTIONS = {
    "Low": "Allow traffic and log event",
    "Medium": "Monitor suspicious activity",
    "High": "Limit traffic rate",
    "Critical": "Block source IP immediately"
}

# Important Network Flow Features
SELECTED_FEATURES = [
    'Flow Duration',
    'Total Fwd Packets',
    'Total Backward Packets',
    'Packet Length Mean',
    'Source Port',
    'Destination Port',
    'Flow IAT Mean',
    'Flow IAT Std',
    'Flow Packets/s',
    'Flow Bytes/s',
    'Fwd Packet Length Max',
    'Bwd Packet Length Max',
    'SYN Flag Count',
    'RST Flag Count',
    'ACK Flag Count'
]
