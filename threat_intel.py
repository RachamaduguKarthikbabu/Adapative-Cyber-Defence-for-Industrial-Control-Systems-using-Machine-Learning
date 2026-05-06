import requests

def lookup_ip(ip_address):
    """Look up IP geolocation and ISP info using ipinfo.io (free, no API key needed)"""
    try:
        # Basic validation — skip private/loopback IPs
        parts = ip_address.strip().split(".")
        if len(parts) != 4:
            return None
        first = int(parts[0])
        if first in [10, 127] or (first == 192 and parts[1] == '168') or (first == 172 and 16 <= int(parts[1]) <= 31):
            return {"ip": ip_address, "note": "Private/local IP — no OSINT available."}
        
        response = requests.get(f"https://ipinfo.io/{ip_address}/json", timeout=5)
        if response.status_code == 200:
            data = response.json()
            return {
                "ip": data.get("ip", ip_address),
                "city": data.get("city", "Unknown"),
                "region": data.get("region", "Unknown"),
                "country": data.get("country", "Unknown"),
                "org": data.get("org", "Unknown ISP"),
                "loc": data.get("loc", "N/A"),
            }
    except Exception:
        pass
    return None
