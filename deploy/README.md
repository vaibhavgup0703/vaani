# Putting the Vaani website online (Oracle Cloud Always Free)

Only the website goes to the server: no client data, no database, no phone line.

**1. Server** (Oracle console): Ubuntu 24.04, shape `VM.Standard.A1.Flex`, 2 OCPU, 6 GB, public IPv4, your `.pub` SSH key.

**2. Open the ports** (Networking > your network > Security list > Ingress rules, source `0.0.0.0/0`):
TCP `80`, TCP `443`, UDP `32768-60999`. The UDP range carries the call audio: without it the page opens but nobody hears anything.

**3. Domain:** add an `A` record pointing to the server's public IP. Browsers allow the microphone only on `https://`, which needs a name.

**4. Pack and copy** (PowerShell, in the project folder, after committing):

    git archive --format=tar.gz -o "$env:TEMP\vaani-site.tar.gz" HEAD run_site.py requirements-site.txt vaani site tenants/vaani deploy
    scp -i "$HOME\.ssh\vaani_oracle" "$env:TEMP\vaani-site.tar.gz" ubuntu@SERVER_IP:

**5. Install** (the script asks for the Gemini and OpenAI keys):

    ssh -i "$HOME\.ssh\vaani_oracle" ubuntu@SERVER_IP
    mkdir -p site && tar xzf vaani-site.tar.gz -C site
    sudo bash site/deploy/setup.sh YOUR_DOMAIN SERVER_IP "https://www.linkedin.com/in/YOUR_PROFILE"

**Update:** steps 4 and 5 again. **Log:** `sudo journalctl -u vaani-site -f`. **Stop:** `sudo systemctl stop vaani-site`.
