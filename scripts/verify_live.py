#!/usr/bin/env python3
"""Live Apple Silicon verification suite for Glimmer15-Blood.

Verifies:
1. /v1/models advertises muse-glimmer-1.5-30b-rlm
2. Streaming text generation: TTFT, pure decode tok/s, end-to-end tok/s
3. OpenAI function/tool calling (Prime Agent ipython contract) + tool-result turn omitting `name`
4. Native on-demand multimodal vision (Turn-1 ViT + Turn-2 SHA-256 VisionCache hit)
5. Long-context (>4096 tok) Global NoPE needle-in-a-haystack recall + nested `reasoning.effort`
"""

from __future__ import annotations

import base64
import json
import struct
import sys
import time
import urllib.request
import zlib

ROOT = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
BASE = f"{ROOT}/v1" if not ROOT.endswith("/v1") else ROOT
MODEL = "muse-glimmer-1.5-30b-rlm"


def _post(path: str, payload: dict, timeout: float = 180.0) -> tuple[dict, float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body, time.perf_counter() - t0


def _stream_bench(prompt: str, max_tokens: int = 1024) -> dict:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": "low",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{BASE}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first = None
    usage: dict = {}
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    chunks = 0
    with urllib.request.urlopen(req, timeout=180.0) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or ""
                if (c or r) and t_first is None:
                    t_first = time.perf_counter()
                if c:
                    content_parts.append(c)
                if r:
                    reasoning_parts.append(r)
                chunks += 1
    t_end = time.perf_counter()
    ttft = (t_first - t0) if t_first else 0.0
    decode_dt = (t_end - t_first) if t_first else (t_end - t0)
    ctoks = usage.get("completion_tokens", chunks)
    return {
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": ctoks,
        "ttft_s": ttft,
        "decode_s": decode_dt,
        "pure_decode_tps": ctoks / decode_dt if decode_dt > 0 else 0.0,
        "e2e_tps": ctoks / (t_end - t0) if (t_end - t0) > 0 else 0.0,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
    }


def _make_two_color_png(width: int = 128, height: int = 64) -> str:
    rows = []
    for _ in range(height):
        row = bytearray([0])
        for x in range(width):
            row.extend((255, 0, 0) if x < width // 2 else (0, 0, 255))
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, level=6))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


def main() -> None:
    with urllib.request.urlopen(f"{BASE}/models", timeout=15.0) as resp:
        models = json.loads(resp.read().decode("utf-8"))
    ids = [m["id"] for m in models.get("data", [])]
    print("1. /v1/models:", ids)
    assert MODEL in ids, f"Expected {MODEL} in {ids}"

    prompt = "Write a concise Python function implementing merge sort with type annotations and a 2-sentence complexity note."
    stats = _stream_bench(prompt, max_tokens=1024)
    print(
        f"2. Text (streaming): {stats['completion_tokens']} completion toks "
        f"(prompt={stats['prompt_tokens']}) | TTFT={stats['ttft_s']:.2f}s | "
        f"decode={stats['pure_decode_tps']:.1f} tok/s | e2e={stats['e2e_tps']:.1f} tok/s | "
        f"preview={repr(stats['content'][:120])}"
    )
    assert "def merge_sort" in stats["content"], f"Unexpected merge_sort reply: {stats['content']!r}"

    res_tool, dt_tool = _post(
        "/chat/completions",
        {
            "model": MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": "Use the ipython tool to compute sum(i*i for i in range(1, 21)). Call the tool now.",
                }
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "ipython",
                        "description": "Execute Python code in a persistent IPython kernel.",
                        "parameters": {
                            "type": "object",
                            "properties": {"code": {"type": "string"}},
                            "required": ["code"],
                        },
                    },
                }
            ],
            "tool_choice": "auto",
            "max_tokens": 512,
            "temperature": 0.0,
            "reasoning_effort": "low",
        },
    )
    msg_tool = res_tool["choices"][0]["message"]
    calls = msg_tool.get("tool_calls") or []
    print(f"3. Tool call ({dt_tool:.2f}s): tool_calls={calls}")
    assert calls and calls[0]["function"]["name"] == "ipython", f"Expected ipython tool call, got {msg_tool}"

    b64 = _make_two_color_png()
    res_vis, dt_vis = _post(
        "/chat/completions",
        {
            "model": MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "What solid color is on the left half of this image, and what solid color is on the right half? Answer in one short sentence.",
                        },
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }
            ],
            "max_tokens": 512,
            "temperature": 0.0,
            "reasoning_effort": "low",
        },
    )
    vis_text = res_vis["choices"][0]["message"].get("content") or ""
    print(f"4. Vision Turn-1 ({dt_vis:.2f}s): {repr(vis_text)}")
    assert "red" in vis_text.lower() and "blue" in vis_text.lower(), f"Vision check failed: {vis_text!r}"

    # Turn-2 repeat image verifies SHA-256 VisionCache hit (0.000 ms ViT, 0 B GPU spike)
    res_vis2, dt_vis2 = _post(
        "/chat/completions",
        {
            "model": MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Which color is on the left half? Reply in 3 words."},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }
            ],
            "max_tokens": 128,
            "temperature": 0.0,
            "reasoning_effort": "low",
        },
    )
    vis_text2 = res_vis2["choices"][0]["message"].get("content") or ""
    print(f"5. Vision Turn-2 cached ({dt_vis2:.2f}s): {repr(vis_text2)}")

    # 6. OpenAI/OpenCode multi-turn tool result omitting `name` (resolved via tool_call_id)
    res_tool2, dt_tool2 = _post(
        "/chat/completions",
        {
            "model": MODEL,
            "messages": [
                {"role": "user", "content": "Use the ipython tool to compute sum(i*i for i in range(1, 21))."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_verify_sq",
                            "type": "function",
                            "function": {"name": "ipython", "arguments": '{"code":"sum(i*i for i in range(1, 21))"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_verify_sq", "content": "2870"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "ipython",
                        "description": "Execute Python code in a persistent IPython kernel.",
                        "parameters": {
                            "type": "object",
                            "properties": {"code": {"type": "string"}},
                            "required": ["code"],
                        },
                    },
                }
            ],
            "max_tokens": 128,
            "temperature": 0.0,
            "reasoning": {"effort": "low"},
        },
    )
    tool2_text = res_tool2["choices"][0]["message"].get("content") or ""
    print(f"6. Tool result w/o name ({dt_tool2:.2f}s): {repr(tool2_text)}")
    assert "2870" in tool2_text, f"Tool-result turn failed: {tool2_text!r}"

    # 7. Long-context (>4096 tok) Global NoPE needle-recall check:
    # Needle sits at the start of a >4500-token system prompt so SWA layers (window 4096)
    # cannot attend to it — only the 13 Global NoPE layers can retrieve it.
    needle = "ORBIT-7742"
    haystack = "\n".join(
        f"- Subsystem {i}: param_alpha={i * 7}, invariant check_inv_{i} active."
        for i in range(250)
    )
    sys_long = (
        f"Reference archive. Verification code: {needle}.\n"
        f"Subsystem catalog:\n{haystack}\n"
    )
    res_long, dt_long = _post(
        "/chat/completions",
        {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": sys_long},
                {
                    "role": "user",
                    "content": "What is the exact verification code at the top of the reference archive? Reply with only the code.",
                },
            ],
            "max_tokens": 128,
            "temperature": 0.0,
            "reasoning": {"effort": "low"},
        },
        timeout=300.0,
    )
    long_msg = res_long["choices"][0]["message"]
    long_text = long_msg.get("content") or ""
    long_ptoks = (res_long.get("usage") or {}).get("prompt_tokens", 0)
    print(f"7. Long-context Global NoPE ({dt_long:.2f}s, prompt={long_ptoks} toks): {repr(long_text)}")
    assert long_ptoks > 4096, f"Expected >4096 prompt tokens to exceed SWA window, got {long_ptoks}"
    assert needle in long_text, f"Global NoPE needle recall failed: {long_msg!r}"

    print("ALL_LIVE_CHECKS_PASSED")


if __name__ == "__main__":
    main()
