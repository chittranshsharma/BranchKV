"""Gradio entry point. The only public operation is a bounded pair of continuations."""

import json
import os
from pathlib import Path

import spaces  # Install ZeroGPU hooks before importing torch.
import gradio as gr
from huggingface_hub import snapshot_download

from branchkv.model import NAME, REVISION
from branchkv.public_demo import build_model, stream

HERE = Path(__file__).parent
path = os.environ.get("BRANCHKV_MODEL") or snapshot_download(
    NAME, revision=REVISION, allow_patterns=["*.json", "merges.txt", "model.safetensors"]
)
model = build_model(path)


@spaces.GPU(duration=45)
def generate(prompt, task_a, task_b, limit):
    if limit not in ("16", "32", "64"):
        raise gr.Error("Select a token limit.")
    try:
        for update in stream(model, prompt, task_a, task_b, int(limit)):
            yield json.dumps(update, separators=(",", ":"))
    except ValueError as exc:
        raise gr.Error(str(exc)) from None


with gr.Blocks(title="BranchKV · Live Qwen") as demo:
    gr.HTML(
        '<div class="mast"><strong>BranchKV</strong><span>Qwen2.5-Coder · 1.5B</span>'
        '<a href="https://github.com/chittranshsharma/BranchKV" target="_blank" rel="noopener">GitHub ↗</a></div>'
    )
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=290):
            prompt = gr.Textbox(
                label="Shared prompt",
                lines=5,
                max_lines=8,
                max_length=4096,
                value="Write a function named add that takes two numbers and returns their sum. "
                "Use descriptive argument names. Return only the code.",
            )
            first = gr.Textbox(label="Branch A", value="Use Python.", max_length=512)
            second = gr.Textbox(label="Branch B", value="Use JavaScript.", max_length=512)
            budget = gr.Radio(["16", "32", "64"], label="Tokens per branch", value="32")
            run = gr.Button("Fork and generate", variant="primary", elem_id="fork-run")
            cancel = gr.Button("Stop", variant="stop", size="sm")
            gr.Markdown(
                "Runs on Hugging Face ZeroGPU. Prompts leave your device. Avoid sensitive text. "
                "Queue and daily limits apply. Generated code can be incorrect.\n\n"
                "[Run privately in your browser with SmolLM2 ↗](https://chittranshsharma.github.io/BranchKV/?play=1&fork=1)"
            )
        with gr.Column(scale=9, min_width=290):
            view = gr.HTML(
                value=None,
                html_template="<div></div>",
                js_on_load=(HERE / "viewer.js").read_text(encoding="utf-8")
                + "\nBranchKV.mount(element,watch,props);",
                apply_default_css=False,
            )
    job = run.click(
        generate,
        [prompt, first, second, budget],
        view,
        concurrency_limit=1,
        trigger_mode="once",
        show_progress="minimal",
        api_name="fork",
    )
    cancel.click(fn=None, cancels=[job], queue=False)

if __name__ == "__main__":
    demo.queue(max_size=8).launch(
        share=False,
        ssr_mode=False,
        footer_links=[],
        theme=gr.themes.Soft(primary_hue="cyan", font=["system-ui", "sans-serif"]),
        css=(HERE / "space.css").read_text(encoding="utf-8"),
    )
