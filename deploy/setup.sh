#!/usr/bin/env bash
# Sets up, or updates, the Vaani website on an Ubuntu 24.04 server. Safe to run again.
#   sudo bash setup.sh <domain> <public ip> [contact link]
set -euo pipefail

[ "$(id -u)" = 0 ] || { echo "run it with sudo"; exit 1; }
[ $# -ge 2 ] || { echo "usage: sudo bash setup.sh <domain> <public ip> [contact link]"; exit 1; }
DOMAIN=$1 PUBLIC_IP=$2 CONTACT=${3:-}
APP=/opt/vaani KEYS=/etc/vaani.env
SRC=$(cd "$(dirname "$0")/.." && pwd)

echo "== 1/6 programs"
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -yq caddy curl iptables-persistent

echo "== 2/6 website files"
id vaani >/dev/null 2>&1 || useradd --system --home-dir "$APP" --shell /usr/sbin/nologin vaani
mkdir -p "$APP/data"
for part in run_site.py requirements-site.txt vaani site tenants; do
  rm -rf "${APP:?}/$part"
  cp -r "$SRC/$part" "$APP/$part"
done
chown -R root:root "$APP"; chown -R vaani:vaani "$APP/data"; chmod 700 "$APP/data"

echo "== 3/6 Python 3.14 and libraries (the version this was tested with)"
export UV_PYTHON_INSTALL_DIR=$APP/python UV_CACHE_DIR=/var/cache/uv
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh
[ -x "$APP/.venv/bin/python" ] || uv venv --python 3.14 "$APP/.venv"
uv pip install --python "$APP/.venv/bin/python" -r "$APP/requirements-site.txt"
# Sentence data for the voice library. The website's user may not write here, so it cannot fetch it later.
"$APP/.venv/bin/python" -m nltk.downloader -q -d "$APP/.venv/nltk_data" punkt_tab

echo "== 4/6 keys (typed here, not shown, kept only in $KEYS)"
touch "$KEYS"; chmod 600 "$KEYS"
put() { sed -i "/^$1=/d" "$KEYS"; printf '%s=%s\n' "$1" "$2" >> "$KEYS"; }
for key in GEMINI_API_KEY OPENAI_API_KEY; do
  if ! grep -q "^$key=." "$KEYS"; then read -rsp "$key: " value; echo; put "$key" "$value"; fi
done
put SITE_PUBLIC_IP "$PUBLIC_IP"
[ -z "$CONTACT" ] || put SITE_CONTACT_URL "$CONTACT"

echo "== 5/6 firewall: web (80, 443) and call audio (UDP)"
open_port() { iptables -C INPUT "$@" -j ACCEPT 2>/dev/null || iptables -I INPUT 1 "$@" -j ACCEPT; }
open_port -p tcp --dport 80
open_port -p tcp --dport 443
open_port -p udp --dport 32768:60999
netfilter-persistent save

echo "== 6/6 start"
cat > /etc/caddy/Caddyfile <<CADDY
$DOMAIN {
    encode gzip
    request_body {
        max_size 64KB
    }
    reverse_proxy 127.0.0.1:7870
}
CADDY
cp "$SRC/deploy/vaani-site.service" /etc/systemd/system/
systemctl daemon-reload
systemctl enable vaani-site caddy
systemctl restart vaani-site caddy

for _ in $(seq 60); do
  curl -sf http://127.0.0.1:7870/healthz && { echo; echo "Live: https://$DOMAIN"; exit 0; }
  sleep 2
done
echo "The website did not start. Its log:"; journalctl -u vaani-site -n 40 --no-pager; exit 1
