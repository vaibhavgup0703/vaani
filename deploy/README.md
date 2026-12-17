# Putting the Vaani website online

Only the website goes to the server: no client data, no database, no phone line.

**1. Server:** Ubuntu 24.04 with 2 GB of memory or more, a public IPv4 address, and your `.pub` SSH key. One of these:
- **AWS free plan:** region Mumbai (`ap-south-1`), type `t3.small`, 20 GB disk. The plan ends after 6 months or when the credit is used up.
- **Oracle Always Free:** shape `VM.Standard.A1.Flex`, 2 OCPU, 4 GB. Not more memory: Oracle may take back a free server whose processor, network and memory all stay under 20% for a week.
- **A server that already runs another website** through the `caddy` service, with 1 GB of memory free. That site stays as it is.

**2. Open the ports** (AWS: security group. Oracle: security list), source `0.0.0.0/0`:
TCP `80`, TCP `443`, UDP `32768-60999`. The UDP range carries the call audio: without it the page opens but nobody hears anything. SSH (TCP `22`) only from your own address.

**3. Domain:** add an `A` record pointing to the server's public IP. Browsers allow the microphone only on `https://`, which needs a name.
On Cloudflare choose "DNS only" (grey cloud): through the proxy all visitors share Cloudflare's addresses, and the limit per visitor would block everyone.

**4. Pack and copy** (PowerShell, in the project folder, after committing):

    git archive --format=tar.gz -o "$env:TEMP\vaani-site.tar.gz" HEAD run_site.py requirements-site.txt vaani site tenants/vaani deploy
    scp -i "$HOME\.ssh\vaani_oracle" "$env:TEMP\vaani-site.tar.gz" ubuntu@SERVER_IP:

**5. Install** (the script asks for the Gemini and OpenAI keys):

    ssh -i "$HOME\.ssh\vaani_oracle" ubuntu@SERVER_IP
    mkdir -p site && tar xzf vaani-site.tar.gz -C site
    sudo bash site/deploy/setup.sh YOUR_DOMAIN SERVER_IP "https://www.linkedin.com/in/YOUR_PROFILE"

**Update:** steps 4 and 5 again. **Log:** `sudo journalctl -u vaani-site -f`. **Stop:** `sudo systemctl stop vaani-site`.
