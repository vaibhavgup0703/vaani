#!/usr/bin/env bash
# Sets up, or updates, the Vaani website on an Ubuntu 24.04 server. Safe to run again.
# Another website on this server stays as it is: Caddy gets one extra file for our address.
#   sudo bash setup.sh <domain> <public ip> [contact email] [telegram name]
set -euo pipefail

[ "$(id -u)" = 0 ] || { echo "run it with sudo"; exit 1; }
[ $# -ge 2 ] || { echo "usage: sudo bash setup.sh <domain> <public ip> [contact email] [telegram name]"; exit 1; }
DOMAIN=$1 PUBLIC_IP=$2 EMAIL=${3:-} TELEGRAM=${4:-}
APP=/opt/vaani KEYS=/etc/vaani.env
SRC=$(cd "$(dirname "$0")/.." && pwd)

# Check first, change later.
used_by_other() { ss -ltnH "sport = :$1" | grep -q . && ! systemctl is-active -q "$2"; }
for port in 80 443; do
  if used_by_other $port caddy; then echo "Port $port belongs to another program, not to the caddy service. Nothing was changed."; ss -ltnp "sport = :$port"; exit 1; fi
done
if used_by_other 7870 vaani-site; then echo "Port 7870 is taken. Nothing was changed."; ss -ltnp "sport = :7870"; exit 1; fi
free_mb=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
if [ "$free_mb" -lt 1000 ] && ! systemctl is-active -q vaani-site; then echo "Only $free_mb MB of memory is free; the website needs 1000. Nothing was changed."; exit 1; fi
HAD_CADDY=$(command -v caddy || true)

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
[ -z "$EMAIL" ] || put SITE_CONTACT_EMAIL "$EMAIL"
[ -z "$TELEGRAM" ] || put SITE_CONTACT_TELEGRAM "${TELEGRAM#@}"
# Contact-form messages: a Telegram bot from @BotFather. Skipped = they are only saved on this server.
key_of() { sed -n "s/^$1=//p" "$KEYS"; }
if [ -z "$(key_of TELEGRAM_BOT_TOKEN)" ]; then
  read -rsp "TELEGRAM_BOT_TOKEN (from @BotFather; Enter = skip): " value; echo
  [ -z "$value" ] || put TELEGRAM_BOT_TOKEN "$value"
fi
if [ -n "$(key_of TELEGRAM_BOT_TOKEN)" ] && [ -z "$(key_of TELEGRAM_CHAT_ID)" ]; then
  read -rp "In Telegram, send your bot any message, then press Enter here. " _
  # The token goes in through the environment, not the command line, where other users could see it.
  if chat=$(cd "$APP" && TELEGRAM_BOT_TOKEN=$(key_of TELEGRAM_BOT_TOKEN) .venv/bin/python -m vaani.contact chat-id); then
    put TELEGRAM_CHAT_ID "$chat"
    (cd "$APP" && TELEGRAM_BOT_TOKEN=$(key_of TELEGRAM_BOT_TOKEN) TELEGRAM_CHAT_ID=$chat .venv/bin/python -m vaani.contact test) || true
  else
    echo "Telegram is not connected yet: messages are only saved on this server. Run this script again to retry."
    echo "A wrong token? Remove it first: sudo sed -i '/^TELEGRAM_BOT_TOKEN=/d' $KEYS"
  fi
fi

echo "== 5/6 firewall: web (80, 443) and call audio (UDP)"
open_port() { iptables -C INPUT "$@" -j ACCEPT 2>/dev/null || iptables -I INPUT 1 "$@" -j ACCEPT; }
open_port -p tcp --dport 80
open_port -p tcp --dport 443
open_port -p udp --dport 32768:60999
netfilter-persistent save

echo "== 6/6 start"
MAIN=/etc/caddy/Caddyfile
mkdir -p /etc/caddy/sites
cp "$MAIN" "$MAIN.before-vaani"
# Caddy's sample page, exactly as its package installed it (our import line aside), is no one's website.
# Checked by the package's own checksum: an earlier run stopped midway may have left it.
caddy_sample() {
  local want
  want=$(dpkg-query -W -f='${Conffiles}\n' caddy 2>/dev/null | awk '$1 == "/etc/caddy/Caddyfile" {print $2}' || true)
  [ -n "$want" ] && [ "$(grep -vxF 'import sites/*.caddy' "$MAIN" | sed -e :a -e '/^\n*$/{$d;N;ba' -e '}' | md5sum | cut -d' ' -f1)" = "$want" ]
}
if [ -z "$HAD_CADDY" ] || caddy_sample; then : > "$MAIN"; fi   # we installed Caddy, or it is still the sample
grep -qxF "import sites/*.caddy" "$MAIN" || printf '\nimport sites/*.caddy\n' >> "$MAIN"
cat > /etc/caddy/sites/vaani.caddy <<CADDY
$DOMAIN {
    encode gzip
    request_body {
        max_size 64KB
    }
    reverse_proxy 127.0.0.1:7870
}
CADDY
if ! caddy validate --config "$MAIN" >/tmp/caddy-check.log 2>&1; then
  cp "$MAIN.before-vaani" "$MAIN"; rm /etc/caddy/sites/vaani.caddy
  echo "Caddy refused the new settings, so they were taken back:"; tail -5 /tmp/caddy-check.log; exit 1
fi
# The site's log holds visitors' IP addresses (personal data): keep it 30 days. Only when Caddy serves
# Vaani alone: on a server shared with another website, its logs are not ours to shorten.
serves_only_vaani() {
  [ -z "$(grep -vxE '[[:space:]]*(import sites/\*\.caddy)?[[:space:]]*' "$MAIN")" ] &&
  [ "$(ls "${MAIN%/*}/sites")" = "vaani.caddy" ]
}
if serves_only_vaani; then
  mkdir -p /etc/systemd/journald.conf.d
  printf '[Journal]\nMaxRetentionSec=30day\nMaxFileSec=1day\n' > /etc/systemd/journald.conf.d/vaani.conf
  systemctl restart systemd-journald
else
  echo "Logs: another website runs here too, so how long logs are kept was left as it is."
fi
cp "$SRC/deploy/vaani-site.service" /etc/systemd/system/
systemctl daemon-reload
systemctl enable vaani-site caddy
systemctl restart vaani-site
systemctl reload-or-restart caddy                     # reload: other websites here are not interrupted

for _ in $(seq 60); do
  curl -sf http://127.0.0.1:7870/healthz && { echo; echo "Live: https://$DOMAIN"; exit 0; }
  sleep 2
done
echo "The website did not start. Its log:"; journalctl -u vaani-site -n 40 --no-pager; exit 1
