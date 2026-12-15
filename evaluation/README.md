# Middleware plugin experiments

The MSc cache optimization project in [PR #50](https://github.com/EfficientContext/ContextPilot/pull/50) contributes five opt-in [plugins](../refactored_plugins/). The default ContextPilot server does not run the experimental pipeline. See the [mock proxy](core_merge/mock_proxy.py) for an example combining skill selection, conversation deduplication, batch ordering and KV lookup. The benchmark runners also support semantic pruning.

From the source checkout, install the test dependencies and run the offline plugin tests.

```sh
python -m pip install -e '.[dev]'
python -m pytest tests/test_{dedup_plugin,reorder_plugin,kv_lookup,skill_index}.py
```

For the semantic pruning experiments, install `sentence-transformers` separately. It loads `all-MiniLM-L6-v2`. Use text-only messages and `shadow_mode=True` for deduplication when the model cannot resolve references to earlier turns. Shadow savings are estimates. Pruning changes model inputs and can affect accuracy.

The [architecture](../assets/architecture.png), [VRAM chart](../assets/vram_chart.png) and [measurements](benchmark_data/) describe the research setup. The [benchmark scripts](benchmarks/) can call paid APIs, download datasets and generate executable code. Run generated programs only in an isolated disposable sandbox without credentials or network access. Review paths and isolation settings before using the original [cluster launchers](slurm_launchers/).
