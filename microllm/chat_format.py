"""ChatML-style template, multi-turn, with assistant-only loss masks."""

IM_START, IM_END = "<|im_start|>", "<|im_end|>"


def normalize(example, fmt):
    """-> list of {'role','content'} (assistant turns may carry 'train': bool), or None if unusable.

    Formats: messages, sharegpt, qa, nemotron (Nemotron-SFT v4: reasoning dropped, only the turns
    marked in metadata.train_turns_mask are trained on, the others stay as context)."""
    if fmt == "qa":  # orca-math style: question / answer
        msgs = [{"role": "user", "content": example["question"]},
                {"role": "assistant", "content": example["answer"]}]
    elif fmt == "sharegpt":
        rmap = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant",
                "system": "system"}
        msgs = [{"role": rmap.get(m["from"], "user"), "content": m["value"]}
                for m in example["conversations"]]
    elif fmt == "nemotron":
        conv = example["messages"]
        marks = (example.get("metadata") or {}).get("train_turns_mask")
        if not marks or len(marks) != len(conv):
            return None
        msgs = []
        for m, t in zip(conv, marks):
            d = {"role": m["role"], "content": m.get("content")}  # reasoning_content is not copied
            if m["role"] == "assistant":
                d["train"] = bool(t)
            msgs.append(d)
    else:
        conv = example.get("messages") or example.get("conversation")
        msgs = [{"role": m["role"], "content": m["content"]} for m in conv]
    # an empty system prompt carries nothing: drop it
    msgs = [m for m in msgs if not (m["role"] == "system" and not (m["content"] or "").strip())]
    if not msgs or msgs[-1]["role"] != "assistant":
        return None
    for m in msgs:
        c = m["content"]
        if m["role"] not in ("system", "user", "assistant") or not isinstance(c, str) or not c.strip():
            return None
        if "<|im_" in c:  # literal template tokens would corrupt the turn structure
            return None
    return msgs


def encode_chat(tok, msgs, max_len):
    """Returns (ids, labels) with labels=-100 except trained assistant content + <|im_end|>.
    Drops whole trailing turns so the sequence ends on a trained assistant reply."""
    ids, labels = [], []
    s, e = tok.token_to_id(IM_START), tok.token_to_id(IM_END)
    nl = tok.encode("\n").ids
    cut = 0  # end of the last trained assistant turn that fits
    for m in msgs:
        head = [s] + tok.encode(m["role"]).ids + nl
        body = tok.encode(m["content"].strip()).ids + [e] + nl
        ids += head + body
        if m["role"] == "assistant" and m.get("train", True):
            labels += [-100] * len(head) + body[:-1] + [-100]  # no loss on the trailing "\n"
            if len(ids) <= max_len:
                cut = len(ids)
        else:
            labels += [-100] * (len(head) + len(body))
        if len(ids) > max_len:  # nothing later can fit
            break
    if not cut:
        return None
    return ids[:cut], labels[:cut]


def prompt_ids(tok, msgs):
    """History + opening of the assistant turn, for generation."""
    s = tok.token_to_id(IM_START); e = tok.token_to_id(IM_END)
    nl = tok.encode("\n").ids
    ids = []
    for m in msgs:
        ids += [s] + tok.encode(m["role"]).ids + nl + tok.encode(m["content"].strip()).ids + [e] + nl
    return ids + [s] + tok.encode("assistant").ids + nl
