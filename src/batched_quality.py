"""Batched counterpart of benchmark.quality_one, with equivalent choice scoring."""
import torch

@torch.inference_mode()
def quality_batch(model, tokenizer, rows):
    prompts=[]
    for row in rows:
        choices="\n".join(f"{a}. {v}" for a,v in zip(row["choices"]["label"],row["choices"]["text"]))
        prompts.append(tokenizer.apply_chat_template(
            [{"role":"user","content":row["question"]+"\n"+choices+"\nAnswer with only A, B, C or D."}],
            tokenize=False,add_generation_prompt=True))
    tokenizer.padding_side="left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token=tokenizer.eos_token
    x=tokenizer(prompts,return_tensors="pt",padding=True,add_special_tokens=False).to("cuda")
    position_ids=x.attention_mask.long().cumsum(-1)-1
    position_ids.masked_fill_(x.attention_mask==0,0)
    logits=model(**x,position_ids=position_ids,use_cache=False).logits[:,-1,:].float()
    labels=["A","B","C","D"]
    variants=[[tokenizer.encode(a,add_special_tokens=False),tokenizer.encode(" "+a,add_special_tokens=False)] for a in labels]
    assert all(len(v)==1 for group in variants for v in group)
    scores=torch.stack([logits[:,[v[0] for v in group]].max(dim=1).values for group in variants],dim=1)
    preds=scores.argmax(dim=1).tolist()
    return [{"id":row["id"],"expected":row["answer"],"predicted":labels[p],"correct":int(labels[p]==row["answer"])} for row,p in zip(rows,preds)]
