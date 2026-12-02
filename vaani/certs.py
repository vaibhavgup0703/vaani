"""Self-signed HTTPS certificate so phones on the same Wi-Fi can use the microphone.

Browsers only allow the mic on HTTPS (or localhost). The cert covers localhost and
this machine's LAN IPs; it is regenerated when the LAN IP changes. Copied from the
gemini-live-translator project (app/certs.py), where it works on phones.
The certs/ folder holds a private key: it is git-ignored.
"""
from __future__ import annotations

import datetime as dt
import ipaddress
import json
import socket
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID


def lan_ips() -> list[str]:
    ips: set[str] = set()
    try:                                           # the interface used for outbound traffic
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ips.add(s.getsockname()[0])
    except OSError:
        pass
    try:
        ips.update(socket.gethostbyname_ex(socket.gethostname())[2])
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith("127."))


def ensure_cert(folder: Path) -> tuple[Path, Path, list[str]]:
    folder.mkdir(exist_ok=True)
    cert, key, meta = folder / "cert.pem", folder / "key.pem", folder / "ips.json"
    ips = lan_ips()
    if cert.exists() and key.exists() and meta.exists() and json.loads(meta.read_text()) == ips:
        return cert, key, ips

    pk = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Vaani (local)")])
    sans = [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
    sans += [x509.IPAddress(ipaddress.ip_address(ip)) for ip in ips]
    now = dt.datetime.now(dt.timezone.utc)
    c = (x509.CertificateBuilder()
         .subject_name(name).issuer_name(name).public_key(pk.public_key())
         .serial_number(x509.random_serial_number())
         .not_valid_before(now - dt.timedelta(minutes=5))
         .not_valid_after(now + dt.timedelta(days=365))
         .add_extension(x509.SubjectAlternativeName(sans), critical=False)
         .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
         .sign(pk, hashes.SHA256()))
    cert.write_bytes(c.public_bytes(serialization.Encoding.PEM))
    key.write_bytes(pk.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                     serialization.NoEncryption()))
    meta.write_text(json.dumps(ips))
    return cert, key, ips
