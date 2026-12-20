import torch
@torch.no_grad()
def greedy_decode(model, src, src_mask, start_id, end_id, max_len):
    encoder_output, _ = model.encode(src, src_mask)
    tokens = torch.tensor([[start_id]], device=src.device)
    for _ in range(max_len - 1):
        logits, _, _ = model.decode(tokens, encoder_output, src_mask)
        tokens = torch.cat([tokens, logits[:, -1].argmax(dim=-1, keepdim=True)], dim=1)
        if tokens[0, -1] == end_id:
            break
    return tokens[0].tolist()
@torch.no_grad()
def beam_search(model, src, src_mask, start_id, end_id, max_len, beam_size, length_penalty):
    encoder_output, _ = model.encode(src, src_mask)
    beams = torch.tensor([[start_id]], device=src.device)   
    scores = torch.zeros(1, device=src.device)            
    finished = []                                           

    def normalize(score, length):
        return score / ((5 + length) / 6) ** length_penalty

    for _ in range(max_len - 1):
        n = beams.size(0)
        logits, _, _ = model.decode(beams, encoder_output.expand(n, -1, -1), src_mask.expand(n, -1))
        log_probs = torch.log_softmax(logits[:, -1], dim=-1)            
        candidates = scores.unsqueeze(-1) + log_probs                   
        scores, indices = torch.topk(candidates.view(-1), beam_size)   

        parents = indices // log_probs.size(-1)
        next_tokens = indices % log_probs.size(-1)
        beams = torch.cat([beams[parents], next_tokens.unsqueeze(-1)], dim=1)

        ended = next_tokens == end_id
        for tokens, score in zip(beams[ended].tolist(), scores[ended].tolist()):
            finished.append((normalize(score, len(tokens)), tokens))
        beams, scores = beams[~ended], scores[~ended]
        if len(finished) >= beam_size or beams.size(0) == 0:
            break

    if not finished:
        finished = [(normalize(s, len(t)), t) for t, s in zip(beams.tolist(), scores.tolist())]
    return max(finished)[1]
