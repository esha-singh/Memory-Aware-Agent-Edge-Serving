# models/

Place the model file here. It is not shipped with the tree because it is licence-gated.

- File: `Llama-3.2-1B-Instruct-Q4_K_M.gguf` (807 MB)
- Source: Hugging Face, Llama-3.2-1B-Instruct GGUF, Q4_K_M quantisation (accept the Llama 3.2
  licence, then download)
- sha256: `6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83`

Check it before the first run:

```bash
sha256sum models/Llama-3.2-1B-Instruct-Q4_K_M.gguf
```

`server/.env` names the file in `MODEL_FILE`; the compose file mounts this directory read-only
into the llama-server container at `/models`.
