import argparse
import inspect
import re
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch

from model import GPT, GPTConfig
from tokenizer import CharTokenizer, Tokenizer, tokenizer_from_checkpoint
from train import get_device

PERSONAS = ["ROMEO", "JULIET", "HAMLET", "DUKE", "KING RICHARD II", "Nurse"]
_SPEAKER_CUE_RE = re.compile(r"\n\n([A-Z][A-Za-z0-9 '.-]{0,30}):\n")
_SPEAKER_PREFIX_RE = re.compile(r"^[A-Z][A-Za-z0-9 '.-]{0,30}:\n")

_CUSTOM_CSS = """
.gradio-container {
    max-width: 1240px !important;
    margin: 0 auto !important;
    padding: 16px 20px !important;
}
#chat-header h1 {
    margin-bottom: 4px !important;
}
#chat-subtitle p {
    margin-top: 0 !important;
    opacity: 0.85;
    font-size: 0.92rem;
}
#input-row {
    align-items: stretch !important;
    gap: 8px !important;
}
#status-line p {
    font-size: 0.85rem;
    opacity: 0.8;
    margin: 4px 0 0 0 !important;
}
"""

# Gradio's Vite loader adds `crossorigin` (`anonymous`) to same-origin stylesheet links,
# which omits cookies behind auth-gated reverse proxies and causes CSS to fail to load.
_PROXY_CSS_HEAD = """<script>
(() => {
    if (window.__shakespeareProxyCssPatched) return;
    window.__shakespeareProxyCssPatched = true;
    const fixLink = (link) => {
        if (!link || link.tagName !== "LINK" || link.rel !== "stylesheet") return;
        if (!link.hasAttribute("crossorigin")) return;
        try {
            const url = new URL(link.getAttribute("href") || "", window.location.href);
            if (url.origin !== window.location.origin) return;
        } catch {
            return;
        }
        const replacement = document.createElement("link");
        replacement.rel = "stylesheet";
        replacement.href = link.getAttribute("href");
        link.replaceWith(replacement);
    };
    const desc = Object.getOwnPropertyDescriptor(HTMLLinkElement.prototype, "crossOrigin");
    if (desc && desc.set) {
        Object.defineProperty(HTMLLinkElement.prototype, "crossOrigin", {
            get: desc.get,
            set(value) {
                if (this.rel === "stylesheet") return;
                desc.set.call(this, value);
            },
            configurable: true,
        });
    }
    const origSetAttr = HTMLLinkElement.prototype.setAttribute;
    HTMLLinkElement.prototype.setAttribute = function (name, value) {
        if (String(name).toLowerCase() === "crossorigin" && this.rel === "stylesheet") return;
        return origSetAttr.call(this, name, value);
    };
    document.querySelectorAll('link[rel="stylesheet"][crossorigin]').forEach(fixLink);
    new MutationObserver((mutations) => {
        for (const m of mutations) {
            for (const node of m.addedNodes) fixLink(node);
        }
    }).observe(document.head, { childList: true });
})();
</script>"""


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return ""


def _format_raw_block(text: str) -> str:
    longest = max((len(m.group(0)) for m in re.finditer(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}text\n{text}\n{fence}"


def sanitize_text(text: str, tokenizer: Tokenizer) -> tuple[str, list[str]]:
    if not isinstance(tokenizer, CharTokenizer):
        return text, []
    removed = sorted({ch for ch in text if ch not in tokenizer.stoi})
    if not removed:
        return text, []
    cleaned = "".join(ch for ch in text if ch in tokenizer.stoi)
    return cleaned, removed


def format_prompt(
    history: list[dict[str, Any]],
    user_message: str,
    mode: str = "Dialogue",
    persona: str = "ROMEO",
) -> str:
    if mode == "Raw":
        return user_message or "\n"

    chunks: list[str] = []
    for msg in history:
        role = msg.get("role")
        text = _extract_text(msg.get("content", "")).strip()
        if not text:
            continue
        if role == "user":
            chunks.append(f"YOU:\n{text}")
        elif role == "assistant":
            if _SPEAKER_PREFIX_RE.match(text):
                chunks.append(text)
            else:
                chunks.append(f"{persona}:\n{text}")

    cleaned_msg = user_message.strip()
    if cleaned_msg:
        chunks.append(f"YOU:\n{cleaned_msg}")
    chunks.append(f"{persona}:\n")
    return "\n\n".join(chunks[:-1]) + ("\n\n" if len(chunks) > 1 else "") + chunks[-1]


class ChatEngine:
    def __init__(self, ckpt_path: Path, device_name: str = "auto"):
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found at {ckpt_path}. Train one first with: python train.py"
            )
        self.ckpt_path = ckpt_path
        self.device = get_device(device_name)
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)

        self.config = GPTConfig(**ckpt["config"])
        self.tokenizer = tokenizer_from_checkpoint(ckpt)
        self.model = GPT(self.config).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        self.step: int | None = ckpt.get("step")
        self.val_loss: float | None = ckpt.get("val_loss")
        self.param_count = sum(p.numel() for p in self.model.parameters())
        self._lock = threading.Lock()

    def model_summary(self) -> str:
        parts = [
            f"**{self.param_count / 1e6:.2f}M** params",
            f"`{self.config.n_layer}L / {self.config.n_head}H / {self.config.n_embd}D`",
            f"context `{self.config.block_size}`",
            f"tokenizer `{self.tokenizer.name}` (vocab `{self.tokenizer.vocab_size}`)",
            f"device `{self.device}`",
        ]
        if self.step is not None:
            parts.append(f"step `{self.step}`")
        if self.val_loss is not None:
            parts.append(f"val loss `{self.val_loss:.4f}`")
        return " · ".join(parts)

    def stream_reply(
        self,
        history: list[dict[str, Any]],
        user_message: str,
        mode: str = "Dialogue",
        persona: str = "ROMEO",
        max_new_tokens: int = 200,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.9,
        use_cache: bool = True,
        stop_at_next_speaker: bool = True,
        stream_chunk_size: int = 2,
    ) -> Iterator[tuple[str, str]]:
        raw_prompt = format_prompt(history, user_message, mode=mode, persona=persona)
        prompt, removed = sanitize_text(raw_prompt, self.tokenizer)
        if not prompt:
            if isinstance(self.tokenizer, CharTokenizer) and "\n" not in self.tokenizer.stoi:
                prompt = next(iter(self.tokenizer.stoi))
            else:
                prompt = "\n"

        tokens = self.tokenizer.encode(prompt)
        truncated = len(tokens) > self.config.block_size
        if truncated:
            tokens = tokens[-self.config.block_size :]

        prompt_len = len(tokens)
        notes: list[str] = []
        if removed:
            preview = ", ".join(repr(ch) for ch in removed[:8])
            if len(removed) > 8:
                preview += ", ..."
            notes.append(f"Stripped out-of-vocab chars: {preview}")
        if truncated:
            notes.append(f"Prompt trimmed to last {self.config.block_size} tokens")

        idx = torch.tensor([tokens], dtype=torch.long, device=self.device)
        eff_top_k = top_k if top_k > 0 else None
        eff_top_p = top_p if 0.0 < top_p < 1.0 else None

        generated: list[int] = []
        start = time.perf_counter()

        def format_status(done: bool = False) -> str:
            elapsed = max(time.perf_counter() - start, 1e-6)
            tps = len(generated) / elapsed
            total_ctx = min(prompt_len + len(generated), self.config.block_size)
            state = "Done" if done else "Generating"
            base = (
                f"{state} · Context: `{total_ctx}/{self.config.block_size}` tokens · "
                f"Generated: `{len(generated)}` tokens (`{tps:.1f}` tok/s)"
            )
            if notes:
                return base + " · " + " · ".join(notes)
            return base

        with self._lock:
            for step_i, next_tok in enumerate(
                self.model.generate_stream(
                    idx,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=eff_top_k,
                    top_p=eff_top_p,
                    use_cache=use_cache,
                ),
                start=1,
            ):
                generated.append(int(next_tok[0, 0].item()))
                if step_i % stream_chunk_size == 0 or step_i == max_new_tokens:
                    reply = self.tokenizer.decode(generated)
                    if mode == "Dialogue" and stop_at_next_speaker:
                        match = _SPEAKER_CUE_RE.search(reply)
                        if match is not None:
                            reply = reply[: match.start()].rstrip()
                            yield reply, format_status(done=True)
                            return
                    yield reply, format_status(done=False)

        final_reply = self.tokenizer.decode(generated)
        if mode == "Dialogue" and stop_at_next_speaker:
            match = _SPEAKER_CUE_RE.search(final_reply)
            if match is not None:
                final_reply = final_reply[: match.start()].rstrip()
        yield final_reply, format_status(done=True)


def _build_theme(gr: Any) -> Any:
    return gr.themes.Soft(primary_hue="amber", neutral_hue="slate")


def _launch_style_kwargs(gr: Any, demo: Any) -> dict[str, Any]:
    params = inspect.signature(demo.launch).parameters
    kwargs: dict[str, Any] = {}
    if "theme" in params:
        kwargs["theme"] = _build_theme(gr)
    if "css" in params:
        kwargs["css"] = _CUSTOM_CSS
    if "head" in params:
        kwargs["head"] = _PROXY_CSS_HEAD
    return kwargs


def build_demo(engine: ChatEngine) -> Any:
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError(
            "gradio is required for chat.py. Install it with: pip install gradio"
        ) from exc

    max_top_k = min(engine.tokenizer.vocab_size, 200)
    default_top_k = min(40, max_top_k)

    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs: dict[str, Any] = {"title": "Mini Shakespeare Transformer"}
    if "theme" in blocks_params:
        blocks_kwargs["theme"] = _build_theme(gr)
    if "css" in blocks_params:
        blocks_kwargs["css"] = _CUSTOM_CSS
    if "head" in blocks_params:
        blocks_kwargs["head"] = _PROXY_CSS_HEAD

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.Markdown("# Mini Shakespeare Transformer", elem_id="chat-header")
        gr.Markdown(engine.model_summary(), elem_id="chat-subtitle")

        with gr.Row():
            with gr.Column(scale=7, min_width=460):
                chatbot_kwargs: dict[str, Any] = {
                    "height": 480,
                    "placeholder": (
                        "**Mini Shakespeare GPT**\n\n"
                        "Type a line in Dialogue mode to converse with a character, "
                        "or switch to Raw mode for direct text completion."
                    ),
                }
                if "type" in inspect.signature(gr.Chatbot.__init__).parameters:
                    chatbot_kwargs["type"] = "messages"
                chatbot = gr.Chatbot(**chatbot_kwargs)
                with gr.Row(equal_height=True, elem_id="input-row"):
                    msg_box = gr.Textbox(
                        placeholder="Speak, friend, and enter a line...",
                        show_label=False,
                        container=False,
                        lines=1,
                        scale=1,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=0, min_width=84)
                    stop_btn = gr.Button("Stop", variant="stop", scale=0, min_width=76)
                    clear_btn = gr.Button("Clear", scale=0, min_width=76)

                status_md = gr.Markdown("Ready.", elem_id="status-line")
                gr.Examples(
                    examples=[
                        ["What light through yonder window breaks?"],
                        ["Tell me, where is the king tonight?"],
                        ["O fortune, why hast thou forsaken us?"],
                        ["ROMEO:\n"],
                    ],
                    inputs=[msg_box],
                    label="Starter Prompts",
                )

            with gr.Column(scale=3, min_width=290):
                with gr.Group():
                    mode = gr.Radio(
                        choices=["Dialogue", "Raw"],
                        value="Dialogue",
                        label="Prompt Mode",
                    )
                    persona = gr.Dropdown(
                        choices=PERSONAS,
                        value="ROMEO",
                        label="Character (Dialogue Mode)",
                    )
                    stop_at_speaker = gr.Checkbox(
                        value=True,
                        label="Stop at next speaker cue",
                    )
                with gr.Group():
                    temperature = gr.Slider(
                        minimum=0.0,
                        maximum=1.5,
                        value=0.8,
                        step=0.05,
                        label="Temperature",
                    )
                    top_k = gr.Slider(
                        minimum=0,
                        maximum=max_top_k,
                        value=default_top_k,
                        step=1,
                        label="Top-k (0 = off)",
                    )
                    top_p = gr.Slider(
                        minimum=0.05,
                        maximum=1.0,
                        value=0.9,
                        step=0.05,
                        label="Top-p (nucleus)",
                    )
                    max_new_tokens = gr.Slider(
                        minimum=16,
                        maximum=500,
                        value=200,
                        step=8,
                        label="Max new tokens",
                    )
                    use_cache = gr.Checkbox(value=True, label="Use KV cache")

        def respond(
            user_message: str,
            history: list[dict[str, Any]] | None,
            mode_val: str,
            persona_val: str,
            max_tokens_val: int,
            temp_val: float,
            top_k_val: int,
            top_p_val: float,
            cache_val: bool,
            stop_speaker_val: bool,
        ) -> Iterator[tuple[str, list[dict[str, Any]], str]]:
            hist = list(history or [])
            if not user_message.strip():
                yield "", hist, "Enter a message to generate text."
                return

            updated = hist + [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": ""},
            ]
            yield "", updated, "Generating..."

            for reply_text, status in engine.stream_reply(
                history=hist,
                user_message=user_message,
                mode=mode_val,
                persona=persona_val,
                max_new_tokens=int(max_tokens_val),
                temperature=float(temp_val),
                top_k=int(top_k_val),
                top_p=float(top_p_val),
                use_cache=bool(cache_val),
                stop_at_next_speaker=bool(stop_speaker_val),
            ):
                content = (
                    f"{persona_val}:\n{reply_text}"
                    if mode_val == "Dialogue"
                    else _format_raw_block(reply_text)
                )
                updated[-1] = {"role": "assistant", "content": content}
                yield "", updated, status

        gen_inputs = [
            msg_box,
            chatbot,
            mode,
            persona,
            max_new_tokens,
            temperature,
            top_k,
            top_p,
            use_cache,
            stop_at_speaker,
        ]
        gen_outputs = [msg_box, chatbot, status_md]

        submit_evt = msg_box.submit(respond, inputs=gen_inputs, outputs=gen_outputs)
        click_evt = send_btn.click(respond, inputs=gen_inputs, outputs=gen_outputs)
        stop_btn.click(
            fn=lambda: "Generation stopped.",
            inputs=None,
            outputs=[status_md],
            cancels=[submit_evt, click_evt],
        )
        clear_btn.click(
            fn=lambda: ([], "Ready."),
            inputs=None,
            outputs=[chatbot, status_md],
            cancels=[submit_evt, click_evt],
        )

    return demo


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch a Gradio chatbot UI for a trained mini-shakespeare checkpoint"
    )
    parser.add_argument("--ckpt-path", type=str, default="ckpt.pt")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    engine = ChatEngine(Path(args.ckpt_path), device_name=args.device)
    demo = build_demo(engine)
    import gradio as gr

    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        **_launch_style_kwargs(gr, demo),
    )


if __name__ == "__main__":
    main()
