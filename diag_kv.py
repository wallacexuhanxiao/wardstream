#!/usr/bin/env python3
"""Why are KV-mode answer distributions nearly uniform? Compare on the same window:
  A) one full forward over the whole prompt built by apply_chat_template (no chunking)
  B) the chunked KV-append path of stream_kv.KVStreamer
  C) greedy generation of the answer text
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from stream_vlm import load_clip, PROMPT_HEAD
from stream_kv import KVStreamer, QUESTIONS, kv_len

MODEL = sys.argv[1]
CLIPS = Path(sys.argv[2])
S = KVStreamer(MODEL, 2.0)
proc, model, tok = S.processor, S.model, S.tok
q_text, choices = QUESTIONS["state"]
ids = {lab: tok.encode(w[0], add_special_tokens=False)[0] for lab, w in choices.items()}
print("choice ids", ids, flush=True)

for clip, t_end in (("c15", 3), ("c10", 170), ("c19", 150)):
    frames, dur, _ = load_clip(CLIPS / f"{clip}.mp4" if (CLIPS / f"{clip}.mp4").exists() else CLIPS / f"{clip}.webm", 1.0, 2.0, "none", 0.6)
    win = [f for f in frames if t_end - 3 <= f[0] <= t_end]
    content = [{"type": "text", "text": PROMPT_HEAD.format(k=len(win), dt=1)}]
    for t, img, _ in win:
        content += [{"type": "text", "text": f"\n[t = {t:.0f} s] "}, {"type": "image", "image": img}]
    content.append({"type": "text", "text": "\n" + q_text})
    msgs = [{"role": "user", "content": content}]
    enc = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                   return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model(**enc)
        lp = torch.log_softmax(out.logits[0, -1].float(), -1)
        gen = model.generate(**enc, max_new_tokens=12, do_sample=False)
    top = torch.topk(lp, 5)
    print(f"\n== {clip} t={t_end}")
    print("A full-forward probs:", {k: round(lp[v].exp().item(), 4) for k, v in ids.items()},
          "top5:", [(tok.decode([i]), round(p.exp().item(), 3)) for p, i in zip(top.values, top.indices)])
    print("C generated:", repr(tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)))
    print("  prompt tail:", repr(tok.decode(enc["input_ids"][0, -40:])))
    # B) chunked path
    cache, next_pos, n = S.new_stream(len(win))
    for t, img, _ in win:
        _, next_pos, _ = S.encode_frame(cache, t, img, next_pos)
    L0 = kv_len(cache)
    logits, _, _ = S.encode_text(cache, "\n" + q_text + "<|im_end|>\n<|im_start|>assistant\n", next_pos)
    lp2 = torch.log_softmax(logits, -1)
    top2 = torch.topk(lp2, 5)
    print("B chunked probs:", {k: round(lp2[v].exp().item(), 4) for k, v in ids.items()},
          "top5:", [(tok.decode([i]), round(p.exp().item(), 3)) for p, i in zip(top2.values, top2.indices)],
          "cache", L0, "full len", enc["input_ids"].shape[1])
