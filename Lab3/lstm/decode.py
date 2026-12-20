import torch


@torch.no_grad()
def greedy_decode(model, src, src_mask, start_id, end_id, max_len):
    encoder_outputs, state = model.encode(src, src_mask)
    token = torch.tensor([start_id], device=src.device)
    tokens = [start_id]
    for _ in range(max_len - 1):
        logits, state, _ = model.decode_step(token, state, encoder_outputs, src_mask)
        next_id = logits.argmax(dim=-1)
        tokens.append(next_id.item())
        if next_id.item() == end_id:
            break
        token = next_id
    return tokens


@torch.no_grad()
def beam_search(model, src, src_mask, start_id, end_id, max_len, beam_size, length_penalty):
    encoder_outputs, (h, c) = model.encode(src, src_mask)
    beams = [(0.0, [start_id], (h, c))]  # (log_prob_sum, token_ids, (h, c))
    finished = []

    def normalize(score, length):
        return score / ((5 + length) / 6) ** length_penalty

    for _ in range(max_len - 1):
        candidates = []
        for score, tokens, state in beams:
            token = torch.tensor([tokens[-1]], device=src.device)
            logits, next_state, _ = model.decode_step(token, state, encoder_outputs, src_mask)
            log_probs = torch.log_softmax(logits[0], dim=-1)
            top_scores, top_ids = torch.topk(log_probs, beam_size)
            for s, tid in zip(top_scores.tolist(), top_ids.tolist()):
                candidates.append((score + s, tokens + [tid], next_state))

        # Rank all extensions together: only the best beam_size survive, finished or not.
        candidates.sort(key=lambda x: x[0], reverse=True)
        beams = []
        for score, tokens, state in candidates[:beam_size]:
            if tokens[-1] == end_id:
                finished.append((normalize(score, len(tokens)), tokens))
            else:
                beams.append((score, tokens, state))
        if not beams or len(finished) >= beam_size:
            break

    if not finished:
        finished = [(normalize(s, len(t)), t) for s, t, _ in beams]
    return max(finished)[1]
