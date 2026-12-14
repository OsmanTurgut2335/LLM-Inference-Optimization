"""Shared fixed-length inference benchmark; use identically for all conditions."""
import time
import torch

@torch.inference_mode()
def measure_logits(model, ids, new_tokens=64, selective=False):
    """Input already on GPU. First forward includes prefill and first token selection.
    No EOS stopping: fixed generation length, not a natural-language quality test.
    Wall-clock boundaries synchronized; no per-token sync during decode.
    """
    assert new_tokens > 1
    kwargs = {'logits_to_keep': 1} if selective else {'logits_to_keep': 0}
    b, length = ids.shape
    mask = torch.ones((b, length + new_tokens), dtype=torch.long, device=ids.device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    out = model(input_ids=ids, attention_mask=mask[:, :length], use_cache=True, **kwargs)
    shape = list(out.logits.shape)
    dtype = str(out.logits.dtype)
    logits_bytes = out.logits.numel() * out.logits.element_size()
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
    return dict(logits_shape=str(shape), logits_dtype=dtype, logits_bytes=logits_bytes, batch_size=b, prompt_tokens=length, output_tokens=new_tokens,
                ttft_ms=1000*prefill, latency_ms=1000*(end-start),
                tpot_ms=1000*decode/(new_tokens-1),
                prefill_tokens_s=b*length/prefill,
                decode_tokens_s=b*(new_tokens-1)/decode,
                total_tokens_s=b*new_tokens/(end-start),
                requests_s=b/(end-start),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())


@torch.inference_mode()
def correctness(model, ids, selective, new_tokens=64):
    """Untimed: preserve all greedy token IDs and final-position prefill scores."""
    b, length = ids.shape
    mask = torch.ones((b, length+new_tokens), dtype=torch.long, device=ids.device)
    out = model(input_ids=ids, attention_mask=mask[:, :length], use_cache=True,
                logits_to_keep=int(selective))
    shape = list(out.logits.shape)
    dtype = str(out.logits.dtype)
    first_scores = out.logits[:, -1, :].float().cpu()
    token = out.logits[:, -1, :].argmax(-1, keepdim=True)
    cache = out.past_key_values
    tokens = [token]
    del out
    for step in range(1,new_tokens):
        out = model(input_ids=token, attention_mask=mask[:, :length+step],
                    past_key_values=cache,use_cache=True)
        token = out.logits[:, -1, :].argmax(-1,keepdim=True)
        tokens.append(token)
        cache = out.past_key_values
        del out
    return dict(shape=shape,dtype=dtype,scores=first_scores,tokens=torch.cat(tokens,dim=1).cpu())
