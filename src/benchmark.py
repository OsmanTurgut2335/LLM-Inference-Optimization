"""Shared fixed-length inference benchmark; use identically for all conditions."""
import time
import torch

@torch.inference_mode()
def measure_batch(model, ids, new_tokens=64):
    """Input already on GPU. First forward includes prefill and first token selection.
    No EOS stopping: fixed generation length, not a natural-language quality test.
    Wall-clock boundaries synchronized; no per-token sync during decode.
    """
    b, length = ids.shape
    mask = torch.ones((b, length + new_tokens), dtype=torch.long, device=ids.device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    out = model(input_ids=ids, attention_mask=mask[:, :length], use_cache=True)
    token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    cache = out.past_key_values
    del out
    torch.cuda.synchronize()
    first = time.perf_counter()
    for step in range(1, new_tokens):
        out = model(input_ids=token, attention_mask=mask[:, :length+step],
                    past_key_values=cache, use_cache=True)
        token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        cache = out.past_key_values
        del out
    torch.cuda.synchronize()
    end = time.perf_counter()
    prefill = first-start
    decode = end-first
    return dict(batch_size=b, prompt_tokens=length, output_tokens=new_tokens,
                ttft_ms=1000*prefill, latency_ms=1000*(end-start),
                tpot_ms=1000*decode/(new_tokens-1),
                prefill_tokens_s=b*length/prefill,
                decode_tokens_s=b*(new_tokens-1)/decode,
                total_tokens_s=b*new_tokens/(end-start),
                requests_s=b/(end-start),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())

@torch.inference_mode()
def quality_one(model, tokenizer, row):
    """Greedy restricted choice from next-token logits, not free-form generation."""
    choices = "\n".join(f"{a}. {v}" for a,v in zip(row["choices"]["label"],row["choices"]["text"]))
    prompt = tokenizer.apply_chat_template(
        [{"role":"user","content":row["question"]+"\n"+choices+"\nAnswer with only A, B, C or D."}],
        tokenize=False, add_generation_prompt=True)
    x = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    labels = ["A","B","C","D"]
    variants = [[tokenizer.encode(a, add_special_tokens=False), tokenizer.encode(" "+a, add_special_tokens=False)] for a in labels]
    assert all(len(v)==1 for group in variants for v in group), "Expected single-token choice labels"
    logits = model(**x, use_cache=False).logits[0,-1].float()
    scores = torch.stack([logits[[v[0] for v in group]].max() for group in variants])
    pred = labels[int(scores.argmax().item())]
    return {"id":row["id"],"expected":row["answer"],"predicted":pred,"correct":int(pred==row["answer"])}
