"""Static HTTPS server for Soluna. Camera on phones needs HTTPS, so a self-signed
certificate is used: open the page once and choose Advanced -> Continue."""
import logging
import os
import socket
import ssl
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import ip_address
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model" / "weights"   # chỉ phục vụ file .onnx nằm trực tiếp ở đây (URL: /model/<tên>.onnx); dữ liệu/kết quả huấn luyện không bị phục vụ
# chứng chỉ tự ký lưu NGOÀI thư mục dự án (tự tạo lần đầu, dùng lại các lần sau)
CERT_DIR = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".cache") / "soluna" / "certs"
CERT_FILE = CERT_DIR / "server.crt"
KEY_FILE = CERT_DIR / "server.key"
PORT = 8000

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("soluna")


def lan_ip() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("192.0.2.1", 80))
        except OSError as exc:
            raise RuntimeError("Khong tim thay mang IPv4 dang hoat dong.") from exc
        return probe.getsockname()[0]


def _cert_matches_ip(ip: str) -> bool:
    if not (CERT_FILE.exists() and KEY_FILE.exists()):
        return False
    cert = x509.load_pem_x509_certificate(CERT_FILE.read_bytes())
    if cert.not_valid_after_utc < datetime.now(timezone.utc) + timedelta(days=7):
        return False
    san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    return ip_address(ip) in san.get_values_for_type(x509.IPAddress)


def ensure_certificate(ip: str) -> None:
    """Self-signed cert, reused until the laptop's IP changes (keeps the browser exception)."""
    if _cert_matches_ip(ip):
        return
    CERT_DIR.mkdir(parents=True, exist_ok=True)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Soluna")])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name).issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=365))
        .add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(ip_address(ip)), x509.DNSName("localhost")]),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    KEY_FILE.write_bytes(key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ))
    CERT_FILE.write_bytes(cert.public_bytes(serialization.Encoding.PEM))


class Handler(BaseHTTPRequestHandler):
    """Only index.html and model/*.onnx are public."""
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        log.info("%s %s", self.address_string(), fmt % args)

    def _send(self, path: Path, content_type: str) -> None:
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        route = self.path.split("?", 1)[0]
        if route in ("/", "/index.html"):
            return self._send(BASE_DIR / "index.html", "text/html; charset=utf-8")
        if route.startswith("/model/"):
            target = (MODEL_DIR / route[len("/model/"):]).resolve()
            if target.parent == MODEL_DIR.resolve() and target.suffix == ".onnx" and target.is_file():
                return self._send(target, "application/octet-stream")
        self.send_error(404)


class TlsServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        pass  # browsers abort the handshake until the user accepts the certificate


def main() -> None:
    ip = lan_ip()
    ensure_certificate(ip)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(CERT_FILE, KEY_FILE)
    server = TlsServer(("0.0.0.0", PORT), Handler)
    server.socket = context.wrap_socket(server.socket, server_side=True, do_handshake_on_connect=False)

    log.info("Laptop : https://localhost:%s", PORT)
    log.info("Dien thoai (cung Wi-Fi): https://%s:%s", ip, PORT)
    log.info("Lan dau: bam Nang cao -> Tiep tuc truy cap. Nhan Ctrl+C de dung.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
