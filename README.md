# Kaggle Qwen4 via OpenCode

This project runs Qwen4 35B A3B on a Kaggle GPU notebook and exposes an OpenAI-compatible API for OpenCode. The notebook has been tested and works as expected.

## How it works

```text
OpenCode ── HTTPS + bearer token ──▶ public tunnel URL
                                      │
                         auth proxy in Kaggle notebook
                                      │
                             Strata model server
                                      │
                                Qwen4 35B A3B
```

The completed notebook is [`qwen4-35b-a3b-strata.ipynb`](qwen4-35b-a3b-strata.ipynb). It starts the model service and an auth proxy, then exposes the proxy through a tunnel. Keep the model service behind the proxy; the bearer token is checked there.

## How Strata uses the model and memory

Qwen4 35B A3B is a mixture-of-experts model with about 35B total parameters and about 3B active per token. That does not mean the whole model is loaded into VRAM. Strata places model components and frequently used experts in VRAM according to its memory plan; experts that do not fit can remain in system RAM and run on the CPU. The separate PLE (Prompt Lookup Engine) n-gram table is kept in system RAM and consulted when useful for matching or repeated text. It is not a set of model weights, and it is not simply called for every token. Exact placement depends on the pack, GPU, available RAM, and Strata's runtime plan. The notebook selects the `compact` pack and enables `--kv int8` for the KV cache.

## On-demand backup workflow (planned)

The Kaggle notebook is a backup model service, not something that needs to run continuously. The intended workflow is to start it only when requested, then stop the Kaggle session when it is no longer needed.

A future root-level local script will manage that lifecycle: start/push the notebook, wait for the model and tunnel to become ready, then report the current API URL for OpenCode. A bot can call that script on request and report readiness or startup failure. The script should keep credentials in local environment variables or Kaggle Secrets, never in the repository. This workflow is a plan; the local launcher and bot integration have not been added yet.

## Current limitation: Quick Tunnel URL changes

Cloudflare Quick Tunnels assign a temporary random URL. A new Kaggle run or tunnel restart can change it, so OpenCode's `baseURL` must be updated to the URL printed by the notebook. Anyone who knows the URL can reach the proxy, though requests without the bearer token are rejected. Auth protects model access; it does not prevent a flood of rejected requests from using tunnel or notebook capacity.

## Next enhancement: ngrok

The planned tunnel enhancement is to replace Cloudflare Quick Tunnel with ngrok. Configure an ngrok auth token as a Kaggle Secret, start the ngrok tunnel to the notebook's local auth proxy, and have the future local launcher report its public URL for OpenCode with `/v1` appended. A reserved ngrok domain may provide a stable URL if available on the account/plan; otherwise the URL may still change between runs. Keep the existing bearer-token check and consider rate and concurrency limits in the proxy.

## OpenCode setup

The root [`opencode.json`](opencode.json) contains the `kaggle-strata` provider. Set `baseURL` to the current tunnel URL followed by `/v1`, and set `apiKey` to the same token configured in the notebook. Keep credentials private; `.env` is ignored by Git. Start OpenCode from this repository root, or put the provider configuration in your user-level OpenCode config. In an existing OpenCode session, reload the config or restart the session after changing the URL.

Check that the configured model appears with:

```powershell
opencode models
```

Then select `kaggle-strata/qwen4-35b-a3b-compact` in OpenCode.

## Related files

- [`kaggle-cloudflare/`](kaggle-cloudflare/README.md) — previous Cloudflare tunnel implementation and helper scripts.
- [`qwen4-35b-a3b-strata.ipynb`](qwen4-35b-a3b-strata.ipynb) — current completed Kaggle notebook.
