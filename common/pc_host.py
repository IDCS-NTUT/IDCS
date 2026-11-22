"""Sealed, deliberate PC-role selection. No failover or service mutation."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

PC_OFFLINE = "PC host offline -- SIM unavailable"
PC_NOT_READY = "PC host connecting -- SIM unavailable"

PC_IPS = {"desktop": "192.168.0.1", "laptop": "192.168.0.4"}

def seal(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def checked_selection(value):
    fields = {"version", "active_pc_host", "operation", "sha256"}
    if (not isinstance(value, dict) or set(value) != fields or value["version"] != 1
            or value["active_pc_host"] not in PC_IPS or not isinstance(value["operation"], str)
            or not value["operation"] or seal({k:v for k,v in value.items() if k != "sha256"}) != value["sha256"]):
        raise ValueError("sealed active PC host selection required")
    return value

def selection():
    path = Path(os.environ.get("IDCS_PC_HOST_SELECTION", Path(__file__).resolve().parents[1] / "deploy/active-pc-host.json"))
    if path.is_symlink():
        raise ValueError("linked PC host selection refused")
    if path.exists():
        return checked_selection(json.loads(path.read_text()))
    if "IDCS_PC_HOST_SELECTION" in os.environ:
        raise ValueError("required PC host selection missing")
    return None  # Uninstalled developer tooling keeps its authored configuration.

def pc_address():
    value = selection()
    return PC_IPS[value["active_pc_host"] if value else "desktop"]

def project(config):
    value = selection()
    if value is None:
        return config
    address = PC_IPS[value["active_pc_host"]]
    def visit(item):
        if isinstance(item, dict):
            return {k:visit(v) for k,v in item.items()}
        if isinstance(item, (list, tuple)):
            return [visit(v) for v in item]
        if isinstance(item, str):
            if item in PC_IPS.values():
                return address
            if item.startswith(("tcp://", "udp://")):
                endpoint = urlsplit(item)
                if endpoint.hostname in PC_IPS.values():
                    return urlunsplit((endpoint.scheme, address + (":" + str(endpoint.port) if endpoint.port else ""), endpoint.path, endpoint.query, endpoint.fragment))
        return item
    return visit(deepcopy(config))

def require_active(host):
    value = selection()
    if value is None or host not in PC_IPS or value["active_pc_host"] != host:
        raise RuntimeError("PC role inactive on this physical host")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--require-active", choices=tuple(PC_IPS), required=True)
    require_active(p.parse_args().require_active)
