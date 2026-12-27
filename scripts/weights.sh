#!/usr/bin/env bash
set -eu
: "${BRANCHKV_MODEL:?Set BRANCHKV_MODEL to a cache directory outside the repository}"
mkdir -p "$BRANCHKV_MODEL"
cd "$BRANCHKV_MODEL"
base=https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct/resolve/2e1fd397ee46e1388853d2af2c993145b0f1098a
for f in LICENSE config.json generation_config.json merges.txt tokenizer.json tokenizer_config.json vocab.json model.safetensors; do
    if [ ! -s "$f" ]; then
        curl --retry 4 -fLsS -C - "$base/$f" -o "$f.part"
        mv "$f.part" "$f"
    fi
done
sha256sum -c - <<'SUMS'
88f9a17863c05fb313515d2ff74b1098e0c35579f99068e32beda00618508ae0  config.json
1a628a5775bc69cde01c6749a531150ca4d3189652c618a174f7077923acf3b1  generation_config.json
599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3  merges.txt
c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539  tokenizer.json
959e7f1d9a1b7641a6d6ce05ca97b75c7894fcb66cbe5a040406458fb1128ee4  tokenizer_config.json
ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910  vocab.json
832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e  LICENSE
c1b9b30e907950516ba3c646bdf570d8084c25a6410a0cdca80cf04b11bc13a8  model.safetensors
SUMS
