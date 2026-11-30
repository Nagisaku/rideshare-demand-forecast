# Serving layer (MongoDB + Streamlit)

Self-hosted serving stack for the Brooklyn rideshare demand forecast project. Everything runs via Docker Compose, and the dashboard is published at https://rideshare.tonywu.app over a Cloudflare Tunnel without opening inbound ports on the host.

```
docker-compose.yml   mongo, dashboard, loader (profile: tools), cloudflared (profile: tunnel)
.env.example         Required environment variables (copy to .env; never commit .env)
mongo-init/          01-users.js: creates loader, dashboard, and read-only accounts on first init
aggregations/        Five mongosh pattern-analysis pipelines and their recorded outputs
dashboard/           Streamlit app (DATA_SOURCE=mongo|static via data_access.py):
                     pages 1-5 (map, timeline, models, weather versions, data scale),
                     page 6 Deployment (notebook 13 latency study),
                     page 7 Trip Planner (live lag-free HGB forecast with scikit-learn 1.6.1 + Open-Meteo)
loader/              load_mongo.py: loads data/export/*.parquet into MongoDB
data/export/         Parquet export from Colab notebooks 09a and 09b (gitignored)
```

## Setup and run

```bash
cp .env.example .env            # fill in passwords and TAILSCALE_IP, then chmod 600 .env
docker network create edge      # skip if you already have an external "edge" proxy/tunnel network

docker compose up -d mongo

# initial full load from ./data/export (use --month 2025-01 first for a quick check)
docker compose run --rm loader --all
docker compose run --rm loader --check

docker compose up -d --build dashboard
```

After running notebook `09b` (which updates `metrics.parquet`, `manifest.json`, and adds `model_nolag/` under `data/export/`), you only need to reload the small metadata and metrics tables instead of re-importing all daily documents:

```bash
docker compose run --rm loader --tables
docker compose run --rm loader --check
```

To expose the dashboard with the bundled Cloudflare Tunnel container instead of an existing reverse-proxy stack, set `TUNNEL_TOKEN` in `.env` and start the tunnel profile:

```bash
docker compose --profile tunnel up -d
```

MongoDB binds only to `127.0.0.1` and `${TAILSCALE_IP}` (never the public interface). Teammates with Tailscale access can connect via MongoDB Compass using `mongodb://reader_<netid>:<password>@<tailscale-ip>:27017/rideshare?authSource=rideshare`.

## Static mode (without MongoDB)

`./data/export` is already mounted into the dashboard container at `/data/export`, so the app can read those Parquet files directly without MongoDB (useful for keeping the demo online after the semester with lower memory usage):

```bash
sed -i 's/^DATA_SOURCE=.*/DATA_SOURCE=static/' .env
docker compose up -d --build dashboard
docker compose stop mongo       # optional: stop MongoDB (its data volume is kept)
```
