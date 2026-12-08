# oMLX vision model autoselect

Hermes plugin: auxiliary vision (`vision_analyze`, `video_analyze`) uses **the model that is
currently loaded** in the local [oMLX](https://github.com/jundot/omlx) runtime instead of a model
name frozen in `config.yaml`.

## Why

An oMLX runtime keeps one big model resident. A static `auxiliary.vision.model` either fights the
chat model for memory (`507 Cannot load … projected X GB would exceed the dynamic memory ceiling`)
or forces a full reload whenever the resident model changes. This plugin resolves the vision model
per call:

1. the resident **vision-capable** model (most recently used) — the common case, zero extra memory;
2. otherwise the **lightest** vision model that still fits `final_ceiling − current_model_memory`
   reported by `/health`;
3. otherwise the lightest vision model in the library.

Vision capability comes from the runtime itself (`GET /admin/api/models` →
`engine_type: "vlm"`), not from guessing at a `config.json`.

## Install

```bash
hermes plugins install <this-repo-url>        # or: git clone into ~/.hermes/plugins/
hermes config set auxiliary.vision.provider omlx
hermes config set auxiliary.vision.model __loaded__
hermes plugins enable omlx-vision-auto
```

`__loaded__` is the sentinel this plugin recognises. Any other value is passed through untouched,
so the plugin is inert unless you ask for it.

### The pair is a contract: BOTH keys must match

Auto-selection needs `provider: omlx` **and** `model: __loaded__`. Each half alone is a quiet
misconfiguration, so the plugin now says so in the log instead of failing out of sight:

| Config | What happens | Log |
| --- | --- | --- |
| `provider: omlx` + `model: __loaded__` | resident model is used | `debug`: `aux vision → loaded oMLX model <id>` |
| `provider: omlx` + explicit model id | plugin inactive, that fixed model is used | `warning`: `inactive — … is '<id>', not '__loaded__' …` |
| cloud provider + `model: __loaded__` | a local oMLX id cannot be served there; the sentinel is left untouched (the provider error stays visible) | `error`: `… provider is '<p>' … Set auxiliary.vision.provider: omlx` |
| cloud provider + explicit model id | deliberate cloud routing, nothing to say | — |

The first warning is the one that bites in practice: editing a profile rewrites `__loaded__` into
a concrete id (for example a cloud model), the plugin keeps loading and goes silent, and vision
quietly starts running somewhere else.

Optional: `hermes config set auxiliary.vision.fallback_model <model-id>` — used when the resolver
cannot decide (runtime down, no credentials, no vision model in the library).

## Speed

The model the resolver picks is whatever oMLX has resident, so vision inherits its speed. With
nothing loaded it falls back to the *lightest* vision model that fits — often a dense model that
is several times slower than the chat model. A big screenshot can then reach the tool's timeout.
Keep your working model loaded and vision runs on it (measured: `Qwen4-35B-A3B` MoE ≈ 61 tok/s,
26 s per screenshot; a 27B dense ≈ 18 tok/s, timeout on the same file).

## Credentials

The admin API needs the runtime's local API key. Candidates are tried in order — `~/.hermes/.env`,
then the process environment, then the profile secret scope — and the first one the server accepts
wins. That order matters: a long-running gateway can hold a stale key in its environment after the
runtime rotates the secret, and the stale key is exactly what produces
`401 Invalid API key`.

## Verify

```bash
python3 resolver.py     # prints the decision and the model inventory
```

In production, check the runtime's own log rather than the tool result — the line
`Chat completion: model=<id>` in `~/.hermes/plugin-data/omlx/server.log` must name the model that
`/health` says is resident.

## Tests

```bash
python -m pytest -q     # 31 tests, no network, no runtime needed
```

## Caveat

This plugin rebinds one Hermes core attribute (`tools.vision_tools._configured_aux_model`), because
Hermes currently exposes no public hook for auxiliary-task model routing — the `llm_request`
middleware only covers main chat turns. `hermes plugins validate` reports that as a core override,
and the Hermes plugin catalog admits public surfaces only. The behaviour is verified against
Hermes `0.23.x`; a core update that renames that function would silently turn the plugin into a
no-op (the `__loaded__` sentinel would then reach the server verbatim).

## License

MIT
