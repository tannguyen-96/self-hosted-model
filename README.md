# Self-hosted Qwen4 via OpenCode

This repository runs Qwen4 35B A3B on notebook GPUs with [Strata](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) and exposes it as an OpenAI-compatible API for OpenCode through an ngrok tunnel.

Two notebook variants are provided:

- **Kaggle:** [`Kaggle.qwen4-35b-a3b-strata.ipynb`](Kaggle.qwen4-35b-a3b-strata.ipynb) — uses Kaggle Secrets and listens on upstream port `8080`.
- **Google Colab:** [`Colab.qwen4-35b-a3b-strata.ipynb`](Colab.qwen4-35b-a3b-strata.ipynb) — uses Colab `userdata` secrets and listens on upstream port `8082`.

Both run the same Strata model server and bearer-token auth proxy, expose the proxy with ngrok using a reserved domain, and include commented-out Cloudflare Quick Tunnel cells (sections 9, 10, and 12) as an alternative tunnel.

## How it works

```text
OpenCode ── HTTPS + bearer token ──▶ https://<NGROK_DOMAIN>
                                          │
                                     ngrok tunnel
                                          │
                             auth proxy in notebook (port 8081)
                                          │
                             Strata model server (port 8080/8082)
                                          │
                                 Qwen4 35B A3B (compact, kv int8)
```

The notebook starts the model service and an auth proxy, then exposes the proxy through ngrok on a reserved domain. Keep the model service behind the proxy; the bearer token is checked there with a constant-time comparison. Requests with a missing or incorrect key receive HTTP 401 before the model is touched. Authorized responses are streamed back chunk-by-chunk so SSE token streams pass through instead of being buffered. An optional commented-out probe cell (section 8) checks the no-key, bad-key, and good-key cases.

## Model and memory

Qwen4 35B A3B is a mixture-of-experts model with about 35B total parameters and about 3B active per token. That does not mean the whole model is loaded into VRAM. Strata places model components and frequently used experts in VRAM according to its memory plan; experts that do not fit can remain in system RAM and run on the CPU. The separate PLE (Prompt Lookup Engine) n-gram table is kept in system RAM and consulted when useful for matching or repeated text. It is not a set of model weights, and it is not simply called for every token. Exact placement depends on the pack, GPU, available RAM, and Strata's runtime plan. The notebooks select the `compact` pack, a `128k` context (with a note that `64k` is safer and `128k` may need more memory), `--kv int8` for the KV cache, `--vision off`, and `--tune skip`. The `balanced` pack is only recommended if you accept RAM/SSD offload and check token-generation latency.

## Notebook setup

### Kaggle

Add Kaggle Secrets named:

- `API_KEY` — bearer token used by OpenCode.
- `NGROK_DOMAIN` — reserved ngrok domain hostname, without `https://`.
- `NGROK_AUTHTOKEN` — ngrok account auth token (injected into the ngrok process environment by the notebook).

Then run the cells in order:

1. **Import dependencies** (section 1).
2. **Configure the model and local ports** (section 2) — `compact` pack, `128k` context, Strata on `8080` (Kaggle) or `8082` (Colab), auth proxy on `8081`.
3. **Define a command runner** (section 3) — stops the notebook immediately if an install or download command fails.
4. **Download model artifacts** (section 4) — Strata pack, PLE GGUF companion, and tokenizer from Hugging Face.
5. **Install Strata** (section 5) — downloads and runs Strata's install script.
6. **Start the model server** (section 6) — launches Strata with `--access local`, `--kv int8`, `--vision off`, `--tune skip`; keep this cell running.
7. **Add the bearer-token authentication proxy** (section 7).
8. **Optional authentication check** (section 8, commented out).
9. **Install ngrok** (section 9.1) and configure the authtoken.
10. **Start ngrok** (section 10.1) — resolves `NGROK_DOMAIN` and `NGROK_AUTHTOKEN`, starts ngrok against the auth proxy, and prints the endpoint, `https://<NGROK_DOMAIN>/v1` as the OpenCode base URL, and the HTTP status of an authenticated `/v1/models` test request.
11. **Log helper** (section 11) and **monitor ngrok tunnel health** (section 12.1) — polls the model and ngrok once per minute, prints the latest Strata `/metrics` request stats (`finish`, output/prompt tokens, `tok/s`, cache reuse, prompt/decode times), and tails the Strata and ngrok logs if the model or tunnel goes down. Leave this cell running while using OpenCode.

### Google Colab

Use a GPU runtime. Add Colab Secrets named `API_KEY`, `NGROK_DOMAIN` (reserved ngrok domain hostname, without `https://`), and `NGROK_AUTHTOKEN` (ngrok account auth token) and enable notebook access for each. Then run the cells in order. Colab uses port `8082` for Strata and `/qwen4-strata` as the model directory; Kaggle uses port `8080` and `/kaggle/tmp/qwen4-strata`.

Requirements and notes for both notebooks:

- The notebook downloads the selected Strata pack, GGUF companion, and tokenizer from Hugging Face, installs Strata, downloads ngrok, starts `strata` on the local upstream port, starts the auth proxy on `127.0.0.1:8081`, and starts ngrok pointing at the proxy.
- The model is served with the `compact` pack and `--kv int8`. `--access local` keeps Strata bound to the notebook environment.
- ngrok is bound to the reserved `NGROK_DOMAIN`; only one tunnel can use that domain at a time.
- The notebooks include commented-out Cloudflare Quick Tunnel install/start cells (sections 9 and 10, plus the Cloudflare monitor in section 12) that expose the same auth proxy without ngrok. Cloudflare Quick Tunnels assign a temporary random URL that changes on restart, so OpenCode's `baseURL` must be updated to the URL printed by the notebook. Anyone who knows the URL can reach the proxy, though requests without the bearer token are rejected; auth protects model access but does not prevent a flood of rejected requests from using tunnel or notebook capacity.
- Free Colab sessions and Kaggle sessions stop after idle time or the maximum session length. Treat the notebooks as on-demand services that you start when needed.

## On-demand backup workflow (planned)

The notebooks are backup model services, not something that needs to run continuously. The intended workflow is to start one only when requested, then stop the session when it is no longer needed.

A future root-level local script will manage that lifecycle: start/push the notebook, wait for the model and tunnel to become ready, then report the current API URL for OpenCode. A bot can call that script on request and report readiness or startup failure. The script should keep credentials in local environment variables or notebook secrets, never in the repository. This workflow is a plan; the local launcher and bot integration have not been added yet.

## OpenCode setup

The root [`opencode.json`](opencode.json) defines the `qwen4-strata` provider. It reads two environment variables:

- `NGROK_DOMAIN` — your reserved ngrok domain hostname (the config builds `https://{env:NGROK_DOMAIN}/v1`).
- `API_KEY` — the same bearer token configured in the notebook.

`NGROK_AUTHTOKEN` is only needed by the notebook to start ngrok; it is not used by OpenCode.

Set those environment variables in the shell that starts OpenCode, or edit the config locally. Do not put secret values into the tracked `opencode.json`. `.env` files are ignored by Git; see [`.env.example`](.env.example) for the expected variable names.

Check that the configured model appears with:

```powershell
opencode models
```

Then select the `qwen4-35b-a3b-compact` model under the `qwen4-strata` provider in OpenCode. In an existing OpenCode session, reload the config or restart the session after changing the endpoint or credentials.

## Related files

- [`Kaggle.qwen4-35b-a3b-strata.ipynb`](Kaggle.qwen4-35b-a3b-strata.ipynb) — Kaggle notebook for Qwen4 35B A3B via Strata.
- [`Colab.qwen4-35b-a3b-strata.ipynb`](Colab.qwen4-35b-a3b-strata.ipynb) — Google Colab notebook for Qwen4 35B A3B via Strata.
- [`opencode.json`](opencode.json) — OpenCode provider configuration for the `qwen4-strata` provider.
- [`.env.example`](.env.example) — example local environment variable names.
- [`infor.txt`](infor.txt) — environment and model fit notes from the test machine.
