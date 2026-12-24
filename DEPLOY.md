# Deploying RocketLens with Docker

RocketLens (the web GUI in [`RocketLens/`](./RocketLens)) runs as a single Docker
container that bundles everything it needs: Node 22 + Express for the web server
and Python 3.11 with all packages from
[`requirements-3_11.txt`](./requirements-3_11.txt) for computing explanations
(`predict_and_explain.py`). The host only needs Docker.

```
browser ──▶ reverse proxy (nginx, HTTPS) ──▶ 127.0.0.1:<ROCKETLENS_PORT> ──▶ container :3000
                                                                              ├─ RocketLens/server.js
                                                                              └─ python predict_and_explain.py
host folders mounted into the container:
  data/              → /app/data              input datasets (cognitive-circles .h5, ...)
  experiments/data/  → /app/experiments/data  trained classifiers (*.pkl)
  output/            → /app/output            generated explanations (shown by the GUI)
```

Files involved: [`Dockerfile`](./Dockerfile),
[`docker-compose.yml`](./docker-compose.yml),
[`docker-entrypoint.sh`](./docker-entrypoint.sh), [`.env.example`](./.env.example).

## Quick start (local machine)

```bash
cp .env.example .env          # then set UID/GID to the output of `id -u` / `id -g`
docker compose up -d --build  # first build takes several minutes
```

Open <http://localhost:3000>.

## Server requirements

| Resource | Minimum | Recommended | Why |
|---|---|---|---|
| RAM | 8 GB | 16 GB | One SHAP run on `double-freq-test` (one instance) peaked at ~6.3 GB. Larger datasets may need more. |
| CPU | 2 cores | 4+ cores | MiniROCKET and SHAP use several threads. |
| Disk | 30 GB | 50 GB+ | Image ~2.6 GB, `data/` ~0.7 GB, `experiments/data/` ~5.1 GB, plus `output/`, which grows with every run. |
| OS | any Linux with Docker Engine + Compose v2 | Ubuntu 22.04 / 24.04 | |

Browsing existing results needs very little memory; only the **Run** buttons
(which start `predict_and_explain.py`) need the RAM above.

## Deploying on a server

### 1. Install Docker

Skip if `docker compose version` already works.

```bash
sudo apt update
sudo apt install docker.io docker-compose-v2
```

If apt reports `containerd.io : Conflicts: containerd`, Docker's own repository
is already configured on the host; install its packages instead:
`sudo apt install docker-ce docker-ce-cli docker-buildx-plugin docker-compose-plugin`.

### 2. Create a user and get the code

Any user works; the container uses its numeric UID/GID, not its name.

```bash
sudo adduser --disabled-password --gecos "" rocketlens
sudo usermod -aG docker rocketlens         # members of "docker" are effectively root
sudo mkdir -p /srv/rocketlens && sudo chown rocketlens:rocketlens /srv/rocketlens
sudo -iu rocketlens
git clone <repository-url> /srv/rocketlens
```

For a private repository, the server needs a GitHub token or an SSH
[deploy key](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/managing-deploy-keys)
(read-only is enough).

### 3. Copy the data (not in git)

From a machine that has them:

```bash
rsync -avP data/              <user>@<server>:/srv/rocketlens/data/              # required: input datasets
rsync -avP experiments/data/  <user>@<server>:/srv/rocketlens/experiments/data/  # required: trained classifiers
rsync -avP output/            <user>@<server>:/srv/rocketlens/output/            # optional: existing results
```

Copy the folders **before** the first `docker compose up`. If a mounted folder
does not exist yet, Docker creates it owned by root, and the container cannot
write to it (see [Troubleshooting](#troubleshooting)). Then make sure the
deployment user owns everything:

```bash
sudo chown -R rocketlens:rocketlens /srv/rocketlens
```

Without `experiments/data/`, classifiers are retrained on first use: that is
slow, and explanations may differ from those computed elsewhere.

The UCR datasets (FordA, AbnormalHeartbeat, StarLightCurves, HandOutlines) are
downloaded while the image is built and cached in a Docker volume, so they do
not need to be copied.

### 4. Configure `.env`

As the deployment user, in `/srv/rocketlens`:

```bash
cp .env.example .env
sed -i "s/^UID=.*/UID=$(id -u)/; s/^GID=.*/GID=$(id -g)/" .env
```

| Variable | Default | Meaning |
|---|---|---|
| `UID`, `GID` | `1000` | Numeric user/group the container runs as. Must own `data/`, `output/`, `experiments/data/`. Use numbers; the shell's `$UID` is not visible to Compose, so it must be written in `.env`. |
| `ROCKETLENS_PORT` | `3000` | Host port. Choose a free one: `sudo ss -ltnp \| grep :<port>` must print nothing. |
| `ROCKETLENS_BIND` | `127.0.0.1` | Host address. `127.0.0.1`: reachable only through a reverse proxy on the host (recommended). `0.0.0.0`: reachable directly at `http://<server>:<port>`. |
| `ROCKETLENS_MEM_LIMIT` | `8g` | Memory cap for the container. A run that exceeds it is killed inside the container instead of exhausting the host. Keep it below the host's free RAM. |
| `COMPOSE_PROJECT_NAME` | folder name | Change it if `docker compose ls` already shows a project with that name. |

Ports published by Docker bypass `ufw`: with `ROCKETLENS_BIND=0.0.0.0`, the
port is reachable from anywhere the host is reachable, whatever the firewall says.

### 5. Build and start

```bash
cd /srv/rocketlens
docker compose up -d --build
docker compose ps                  # STATUS should become "(healthy)"
docker compose logs -f             # should end with "GUI server running at ..."
curl -sI http://127.0.0.1:${ROCKETLENS_PORT:-3000} | head -1   # HTTP/1.1 200 OK
```

The build needs internet access (pip, npm, UCR downloads). With
`restart: unless-stopped`, the container comes back after a reboot.

### 6. Reverse proxy with nginx and a domain

1. **DNS:** create an `A` record (and `AAAA` for IPv6) for the domain, e.g.
   `rocketlens.example.org`, pointing to the server. Check with
   `dig +short rocketlens.example.org`.

2. **nginx site** (`/etc/nginx/sites-available/rocketlens`; replace the domain
   and port):

   ```nginx
   server {
       listen 80;
       listen [::]:80;
       server_name rocketlens.example.org;

       location / {
           proxy_pass http://127.0.0.1:3000;      # ROCKETLENS_PORT
           proxy_set_header Host $host;
           proxy_set_header X-Real-IP $remote_addr;
           proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
           proxy_set_header X-Forwarded-Proto $scheme;
           proxy_read_timeout 1800s;              # explanation runs take minutes
           proxy_send_timeout 1800s;
       }
   }
   ```

   ```bash
   sudo ln -s /etc/nginx/sites-available/rocketlens /etc/nginx/sites-enabled/
   sudo nginx -t && sudo systemctl reload nginx
   ```

   Use `proxy_pass http://127.0.0.1:<port>`, not `localhost`: `localhost` may
   resolve to IPv6 `::1`, where the container is not listening. The long
   timeouts matter: a **Run** request stays open until Python finishes, and
   nginx's default 60 s would cut it off.

3. **HTTPS:**

   ```bash
   sudo apt install certbot python3-certbot-nginx
   sudo certbot --nginx -d rocketlens.example.org
   ```

   Certbot adds the HTTPS server block and an HTTP→HTTPS redirect. A certificate
   issued for another subdomain can only be reused if it is a wildcard
   (`*.example.org`) or lists this name; check with `sudo certbot certificates`.

The front end always calls the API on the origin the page was loaded from, so
it works behind a proxy, on any host port, or through an SSH tunnel without
configuration.

### 7. Protect it if it is public

Anyone who can open the page can start explanation runs, which take minutes and
several GB of RAM. On a public server, add a password in nginx:

```bash
sudo apt install apache2-utils
sudo htpasswd -c /etc/nginx/rocketlens.htpasswd <username>
```

and inside the `location /` block:

```nginx
auth_basic "RocketLens";
auth_basic_user_file /etc/nginx/rocketlens.htpasswd;
```

## Sharing a host with other containers

- Pick a free `ROCKETLENS_PORT` (see `docker ps` and `sudo ss -ltnp`).
- If a site has both an HTTP (80) and an HTTPS (443) server block, each needs
  its own `proxy_pass`. Changing only one gives a 502 on the other. Check all
  of them with `sudo nginx -T | grep -nE "server_name|listen|proxy_pass"`.
- Run `docker compose` commands from `/srv/rocketlens`; they only affect this
  project. Avoid `docker system prune` / `docker volume prune` on a shared host.

## Updating

```bash
cd /srv/rocketlens
git pull
docker compose up -d --build
```

## Without a registry or internet on the server

Build on a machine with internet, then move the image as a file:

```bash
docker compose build
docker save rocketlens:latest | gzip > rocketlens.tar.gz
scp rocketlens.tar.gz docker-compose.yml .env.example <user>@<server>:/srv/rocketlens/
# on the server:
docker load < rocketlens.tar.gz
docker compose up -d          # no --build
```

## Operations

| Task | Command |
|---|---|
| Logs | `docker compose logs -f` |
| Status / health | `docker compose ps` |
| Restart | `docker compose restart` |
| Stop | `docker compose down` |
| Shell inside the container | `docker compose exec rocketlens sh` |
| Memory use | `docker stats --no-stream` |
| Was a run killed for memory? | `docker inspect <container> --format '{{.State.OOMKilled}}'`, `sudo journalctl -k \| grep -i "killed process"` |

`docker compose down -v` also deletes the `sktime-data` volume (the UCR dataset
cache). It is recreated from the image on the next start.

## Troubleshooting

**The container exits right away with `ERROR: /app/... is not writable by the container user`.**
The host folder is owned by a different user than `UID`/`GID` in `.env`,
typically root, because Docker created it when it did not exist. Fix as the
message says (`sudo chown -R <uid>:<gid> data output experiments/data`), or set
`UID`/`GID` to the folder's owner, then `docker compose up -d`.

**A run fails with `PermissionError: [Errno 13] Permission denied: 'experiments/data/...'`.**
Same cause as above.

**A run fails with `Process exited with code null` and no Python traceback.**
The Python process was killed, almost always for lack of memory. Check
`docker inspect <container> --format '{{.State.OOMKilled}}'`. Raise
`ROCKETLENS_MEM_LIMIT` if the host has room, or use a larger server.

**`502 Bad Gateway`.**
nginx cannot reach the container. Check, in order:
`curl -sI http://127.0.0.1:<port>` (the container itself);
`sudo nginx -T | grep proxy_pass` (every block points to the right port);
`sudo tail /var/log/nginx/error.log`.

**The domain shows another site.**
`server_name` does not match, so nginx used its default site. Check with
`sudo nginx -T | grep server_name`.

**`ModuleNotFoundError` in a run.**
A Python package is missing from `requirements-3_11.txt`. Add it pinned
(`package==version`) and rebuild with `docker compose up -d --build`.

## Development without Docker

`npm start` runs `RocketLens/server.js` with the local Node and Python
(`PYTHON_BIN` selects the interpreter, `PORT` the port). If the page is served
by another static server (e.g. VS Code Live Server), it calls the API at
`http://localhost:3000`; set `window.ROCKETLENS_API_ORIGIN` before `app.js`
loads to use another address.
