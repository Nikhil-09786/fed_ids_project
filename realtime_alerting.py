"""
Automated Real-Time Intrusion Mitigation & Security Response Engine for IoT.

Translates ML intrusion predictions and XAI feature attributions (SHAP/LIME/IG)
into automated edge security actions (Firewall rule generation, IP blocking, Rate limiting).
"""

import os, sys
import json
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class IntrusionMitigationEngine:
    """
    Automated response engine that evaluates threat level and generates
    concrete network mitigation actions.
    """

    def __init__(self, log_path=None):
        self.log_path = log_path or os.path.join(config.LOG_DIR, "mitigation_events.json")
        self.history = []

    def evaluate_and_respond(self, prediction_class_name, confidence, top_features, sample_metadata=None):
        """
        Evaluates an alert and determines the appropriate mitigation response.

        Args:
            prediction_class_name: str (e.g. "DoS", "Probe", "Normal", "R2L", "U2R")
            confidence: float (0.0 to 1.0)
            top_features: list of (feature_name, attribution_score)
            sample_metadata: dict optional (e.g. {"src_ip": "192.168.1.105", "dst_port": 80})

        Returns:
            dict containing mitigation decision and action details.
        """
        if prediction_class_name.lower() in ("normal", "benign"):
            return {
                "action": "ALLOW",
                "risk_level": "LOW",
                "details": "Traffic classified as normal. No action required."
            }

        metadata = sample_metadata or {}
        src_ip = metadata.get("src_ip", "192.168.1.105")
        dst_port = metadata.get("dst_port", 80)

        # Identify primary driver feature from top_features
        top_driver = top_features[0][0] if top_features else "unknown_feature"

        action = "LOG_ALERT"
        risk_level = "MEDIUM"
        firewall_command = None
        description = ""

        if prediction_class_name.upper() in ("DOS", "DDOS"):
            risk_level = "CRITICAL" if confidence > 0.85 else "HIGH"
            action = "BLOCK_SOURCE_IP"
            firewall_command = f"iptables -A INPUT -s {src_ip} -j DROP"
            description = f"Block source IP {src_ip} due to high-volume {prediction_class_name} flood (driven by {top_driver})."

        elif prediction_class_name.upper() in ("PROBE", "PORTSCAN"):
            risk_level = "HIGH"
            action = "RATE_LIMIT_PORT"
            firewall_command = f"iptables -A INPUT -p tcp --dport {dst_port} -m limit --limit 5/min -j ACCEPT"
            description = f"Apply rate-limiting on port {dst_port} due to scanning activity (driven by {top_driver})."

        elif prediction_class_name.upper() in ("R2L", "U2R", "EXPLOIT"):
            risk_level = "CRITICAL"
            action = "QUARANTINE_DEVICE"
            firewall_command = f"iptables -A FORWARD -s {src_ip} -j REJECT"
            description = f"Quarantine device {src_ip} due to remote exploit attempt."

        else:
            action = "FLAG_FOR_AUDIT"
            description = f"Suspicious traffic pattern detected ({prediction_class_name})."

        mitigation_event = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "attack_type": prediction_class_name,
            "confidence": round(float(confidence), 4),
            "top_explanatory_feature": top_driver,
            "risk_level": risk_level,
            "action": action,
            "description": description,
            "firewall_rule": firewall_command
        }

        self._append_to_log(mitigation_event)
        self.history.append(mitigation_event)
        return mitigation_event

    def _append_to_log(self, event):
        try:
            events = []
            if os.path.exists(self.log_path):
                with open(self.log_path, "r") as f:
                    events = json.load(f)
            events.append(event)
            with open(self.log_path, "w") as f:
                json.dump(events, f, indent=2)
        except Exception as e:
            pass
